#!/usr/bin/env python3
"""Compile one RT-DETRv2 R50vd build profile with the registry's existing flow.

model.yaml owns each component's precision. Both components run BF16 activations, which
need no calibrated ranges, so neither calibrates. Full-model fidelity is diagnostic because
quantization can reorder selected queries; COCO evaluation is the task gate.
"""

from __future__ import annotations

import json
import logging
import math
import multiprocessing
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from afe.apis.defines import InputName, QuantizationParams, SkipCalibration, bfloat16_scheme
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from calibration import decoder_inputs, load_images, select_images, to_afe_layout
from model_registry.compile_script import compiler_log_level, parse_arguments, read_mpk_manifest
from model_registry.fetch import sha256_file
from model_registry.fidelity import write_fidelity_report
from model_registry.model import load_model as load_metadata
from surgery import BACKBONE_OUTPUTS, DECODER_INPUTS, INPUT, INPUT_SHAPE, OUTPUTS, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "rt_detr_v2_r50vd"
COMPONENTS = ("backbone", "decoder")
SHAPES = {"backbone": {INPUT: INPUT_SHAPE}, "decoder": DECODER_INPUTS}
OUTPUT_SHAPES = {"backbone": tuple(BACKBONE_OUTPUTS.values()), "decoder": tuple(OUTPUTS.values())}
# How far the floating split and bounded reference logits may move the outputs. Measured on 50 COCO val2017
# images: boxes 1.6e-3 and logits 4.0e-3 at most, on low-score queries, where upstream's float32
# inverse_sigmoid(sigmoid(z)) loses precision that the bounded Clip keeps.
SPLIT_TOLERANCE = {"pred_boxes": 5e-3, "pred_logits": 1e-2}


def _component_parameters(metadata, profile_id):
    """Each component's build parameters, as model.yaml declares them."""
    profiles = [profile for profile in metadata["build_profiles"] if profile["id"] == profile_id]
    if len(profiles) != 1:
        raise ValueError(f"model.yaml declares no build profile {profile_id!r}")
    parameters = {binding["id"]: binding["parameters"] for binding in profiles[0]["components"]}
    if list(parameters) != list(COMPONENTS):
        raise ValueError(
            f"build profile {profile_id!r} declares components {list(parameters)}, expected {list(COMPONENTS)}"
        )
    return parameters


def quantization_config(parameters) -> QuantizationParams:
    """BF16 weights and activations; BF16 needs no calibrated ranges."""
    if parameters != {"precision": "w16a16"}:
        raise ValueError(f"unsupported build parameters {parameters!r}, expected {{'precision': 'w16a16'}}")
    return QuantizationParams(
        calibration_method=SkipCalibration(),
        activation_quantization_scheme=bfloat16_scheme(),
        weight_quantization_scheme=bfloat16_scheme(),
    )


def quantize_component(graph, name, parameters):
    loaded = load_model(onnx_source(str(graph), layout="NCHW"))
    return loaded.quantize(
        calibration_data=None,
        quantization_config=quantization_config(parameters),
        model_name=name,
        log_level=compiler_log_level(),
    )


def audit_mpk(archive, component):
    """Check hardware placement and the public ABI, not incidental adapter topology."""
    names, manifest = read_mpk_manifest(archive)
    plugins = sorted(manifest["plugins"], key=lambda n: n["sequence"])
    mla = [n for n in plugins if n.get("processor") == "MLA"]
    elfs = [n for n in names if n.endswith(".elf")]
    shared_objects = [n for n in names if n.endswith(".so") or ".so." in n]
    processors = sorted({n.get("processor") for n in plugins} - {"MLA", "EV74"})
    if len(mla) != 1 or len(elfs) != 1 or shared_objects or processors:
        raise RuntimeError(
            f"invalid {component} MPK: MLA={len(mla)}, ELF={len(elfs)}, other processors={processors}, "
            f"shared_objects={shared_objects}; expected one MLA partition and EV74 adapters"
        )
    inputs = {n["name"]: n["size"] for n in manifest["input_nodes"]}
    expected = {name: math.prod(shape) * 4 for name, shape in SHAPES[component].items()}
    if inputs != expected:
        raise RuntimeError(f"{component} MPK input interface mismatch: {inputs}, expected {expected}")
    terminal = plugins[-1]
    kernel = terminal.get("config_params", {}).get("kernel")
    sizes = [n["size"] for n in terminal["output_nodes"]]
    expected_sizes = [math.prod(shape) * 4 for shape in OUTPUT_SHAPES[component]]
    if kernel != "pass_through" or sizes != expected_sizes:
        raise RuntimeError(
            f"{component} MPK output interface mismatch: {kernel} {sizes}, expected pass_through {expected_sizes}"
        )
    return manifest


def compile_component(model, root, component):
    output = root / component
    output.mkdir()
    model.compile(output_path=str(output), batch_size=1, log_level=compiler_log_level())
    archives = sorted(output.glob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one {component} MPK, found {len(archives)}")
    audit_mpk(archives[0], component)


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def execute_backbone(model, image):
    tensors = tuple(
        np.asarray(v) for v in model.execute(inputs={InputName(INPUT): to_afe_layout(image[None])}, use_jax=True)
    )
    if len(tensors) != len(OUTPUT_SHAPES["backbone"]) or any(
        v.shape != shape or v.dtype != np.float32 or not np.isfinite(v).all()
        for v, shape in zip(tensors, OUTPUT_SHAPES["backbone"], strict=True)
    ):
        raise ValueError(
            f"quantized backbone outputs {[(v.shape, str(v.dtype)) for v in tensors]}, "
            f"expected finite float32 {list(OUTPUT_SHAPES['backbone'])}"
        )
    return tensors


def decoder_feed(outputs):
    return {
        name: np.ascontiguousarray(value) for name, value in zip(DECODER_INPUTS, decoder_inputs(outputs), strict=True)
    }


def prepare_phase(source, dataset, evaluation_names, work):
    backbone, decoder = prepare_model(source, work / "graphs")
    reference, before, after = session(source), session(backbone), session(decoder)
    values = {name: [] for name in OUTPUTS}
    for image in load_images(dataset, evaluation_names):
        expected = reference.run(None, {INPUT: image[None]})
        heads = before.run(None, {INPUT: image[None]})
        actual = after.run(None, decoder_feed(heads))
        for name, original, modified in zip(OUTPUTS, expected, actual, strict=True):
            np.testing.assert_allclose(
                modified,
                original,
                rtol=0,
                atol=SPLIT_TOLERANCE[name],
                err_msg=f"{name}: floating split/reference-logit approximation",
            )
            values[name].append(original[0])
    np.savez(work / "reference.npz", **{k: np.stack(v) for k, v in values.items()})


def backbone_phase(profile, parameters, dataset, evaluation_names, work):
    """Quantize and compile the backbone, saving its outputs for the decoder phase's fidelity check."""
    model = quantize_component(work / "graphs/backbone.onnx", f"{MODEL_ID}_{profile}_backbone", parameters)
    evaluation = {name: [] for name in BACKBONE_OUTPUTS}
    for image in load_images(dataset, evaluation_names):
        for key, value in zip(BACKBONE_OUTPUTS, execute_backbone(model, image), strict=True):
            # AFE may recycle output storage between executions.
            evaluation[key].append(value[0].copy())
    np.savez(work / "backbone-evaluation.npz", **{k: np.stack(v) for k, v in evaluation.items()})
    compile_component(model, work, "backbone")


def decoder_phase(profile, parameters, work):
    model = quantize_component(work / "graphs/decoder.onnx", f"{MODEL_ID}_{profile}_decoder", parameters)
    compile_component(model, work, "decoder")
    compared = []
    with (
        np.load(work / "backbone-evaluation.npz", allow_pickle=False) as upstream,
        np.load(work / "reference.npz", allow_pickle=False) as reference,
    ):
        count = len(upstream[next(iter(BACKBONE_OUTPUTS))])
        for i in range(count):
            outputs = [upstream[name][i][None] for name in BACKBONE_OUTPUTS]
            actual = model.execute(inputs={InputName(k): v for k, v in decoder_feed(outputs).items()}, use_jax=True)
            # Copied, because the compiler may reuse an output's storage on the next execute.
            compared.append(
                {name: (reference[name][i][None], np.array(value)) for name, value in zip(OUTPUTS, actual, strict=True)}
            )
    write_fidelity_report(
        MODEL_DIR,
        profile,
        compared,
        work,
        reference="Original full ONNX (ONNX Runtime)",
        candidate=f"AFE profile {profile}: backbone -> CPU Top300/Gather -> bounded-reference decoder (JAX execute)",
    )


def execute_phase(target, arguments):
    # AFE can use SystemExit(None) on failure; it must not produce a successful worker.
    try:
        target(**arguments)
    except BaseException as error:
        raise RuntimeError(f"{target.__name__} failed; see its compiler log") from error


def run_phase(target, **arguments):
    """Run one phase in its own process, so the compiler and JAX release their memory before the next."""
    process = multiprocessing.get_context("spawn").Process(
        name=target.__name__, target=execute_phase, args=(target, arguments)
    )
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{target.__name__} failed with exit code {process.exitcode}; see its compiler log")


def compile_model(source, profile, fidelity_dataset, output_dir):
    metadata = load_metadata(MODEL_DIR)
    parameters = _component_parameters(metadata, profile)
    selection = metadata["numerical_fidelity"]["selection"]
    evaluation_names = select_images(fidelity_dataset, selection["seed"], selection["offset"], selection["samples"])
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        work = Path(temporary)
        run_phase(
            prepare_phase,
            source=source,
            dataset=fidelity_dataset,
            evaluation_names=evaluation_names,
            work=work,
        )
        run_phase(
            backbone_phase,
            profile=profile,
            parameters=parameters["backbone"],
            dataset=fidelity_dataset,
            evaluation_names=evaluation_names,
            work=work,
        )
        run_phase(decoder_phase, profile=profile, parameters=parameters["decoder"], work=work)
        output_dir.mkdir(parents=True)
        outputs = []
        for name in COMPONENTS:
            (archive,) = (work / name).glob("*_mpk.tar.gz")
            destination = output_dir / name
            destination.mkdir()
            target = destination / archive.name
            shutil.copyfile(archive, target)
            outputs.append(
                {
                    "component_id": name,
                    "mpk_path": str(target.relative_to(output_dir)),
                    "mpk_sha256": sha256_file(target)[0],
                }
            )
        shutil.copyfile(work / "fidelity.json", output_dir / "fidelity.json")
        document = {
            "model_id": MODEL_ID,
            "build_profile_id": profile,
            "compile_invocation_id": profile,
            "outputs": outputs,
            "derived_graphs": [
                {"component_id": name, "sha256": sha256_file(work / "graphs" / f"{name}.onnx")[0]}
                for name in COMPONENTS
            ],
        }
        (output_dir / "compile-outputs.json").write_text(json.dumps(document, indent=2) + "\n")
    return {entry["component_id"]: output_dir / entry["mpk_path"] for entry in outputs}


def main():
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    outputs = compile_model(arguments.model, arguments.build_profile, arguments.fidelity_dataset, arguments.output_dir)
    for component, archive in outputs.items():
        logging.info("Compiled %s MPK: %s", component, archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
