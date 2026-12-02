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
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
import onnxruntime as ort
from afe.apis.defines import InputName, QuantizationParams, SkipCalibration, bfloat16_scheme
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from calibration import decoder_inputs, load_images, select_images, to_afe_layout
from model_registry.compile_script import compiler_log_level, parse_arguments
from model_registry.fetch import sha256_file
from model_registry.fidelity import write_fidelity_report
from model_registry.model import load_model as load_metadata
from surgery import BACKBONE_OUTPUTS, DECODER_INPUTS, INPUT_SHAPE, OUTPUTS, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "rt_detr_v2_r50vd_discrete"
COMPONENTS = ("backbone", "decoder")
SHAPES = {"backbone": {"input": INPUT_SHAPE}, "decoder": DECODER_INPUTS}
OUTPUT_SHAPES = {"backbone": tuple(BACKBONE_OUTPUTS.values()), "decoder": tuple(OUTPUTS.values())}
# How far the floating split and bounded reference logits may move what the decode reads. The bounded
# Clip moves reference points by about 1e-3, which moves some discrete samples to a neighbouring pixel,
# and the six layers compound it, so raw logits of unlikely classes move more than in the default
# edition. Measured on 50 COCO val2017 images: class scores 0.041 and the boxes of queries scoring
# above CONFIDENT 3.0e-3 at most.
CONFIDENT = 0.3
SCORE_TOLERANCE = 0.1
CONFIDENT_BOX_TOLERANCE = 1e-2


def _component_parameters(metadata, profile_id):
    """Each component's build parameters, as model.yaml declares them."""
    profiles = [profile for profile in metadata["build_profiles"] if profile["id"] == profile_id]
    if len(profiles) != 1:
        raise ValueError(f"model.yaml declares no build profile {profile_id!r}")
    parameters = {binding["id"]: binding["parameters"] for binding in profiles[0]["components"]}
    if list(parameters) != list(COMPONENTS):
        raise ValueError("Expected ordered backbone and decoder components")
    for name, value in parameters.items():
        if value != {"precision": "w16a16"}:
            raise ValueError(f"The {name} must be an uncalibrated W16A16 component, got {value!r}")
    return parameters


def quantization_config(parameters) -> QuantizationParams:
    """BF16 weights and activations; BF16 needs no calibrated ranges."""
    if parameters["precision"] != "w16a16":
        raise ValueError(f"Unsupported precision: {parameters['precision']!r}")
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
    with tarfile.open(archive) as stream:
        members = stream.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or member.issym() or member.islnk():
                raise ValueError(f"Unsafe MPK member: {member.name}")
        names = [m.name for m in members]
        manifests = [n for n in names if n.endswith("_mpk.json")]
        if len(manifests) != 1:
            raise ValueError("Expected one MPK manifest")
        manifest = json.load(stream.extractfile(manifests[0]))
    plugins = sorted(manifest["plugins"], key=lambda n: n["sequence"])
    mla = [n for n in plugins if n.get("processor") == "MLA"]
    if (
        len(mla) != 1
        or len([n for n in names if n.endswith(".elf")]) != 1
        or any(n.endswith(".so") or ".so." in n for n in names)
        or any(n.get("processor") not in ("MLA", "EV74") for n in plugins)
    ):
        raise ValueError("Expected one MLA partition and EV74 adapters, without host model fallback")
    inputs = {n["name"]: n["size"] for n in manifest["input_nodes"]}
    expected = {name: math.prod(shape) * 4 for name, shape in SHAPES[component].items()}
    terminal = plugins[-1]
    if (
        inputs != expected
        or terminal.get("config_params", {}).get("kernel") != "pass_through"
        or [n["size"] for n in terminal["output_nodes"]] != [math.prod(shape) * 4 for shape in OUTPUT_SHAPES[component]]
    ):
        raise ValueError(f"Unexpected {component} public input/output contract")
    return manifest


def compile_component(model, root, component):
    output = root / component
    output.mkdir()
    model.compile(output_path=str(output), batch_size=1, log_level=compiler_log_level())
    archives = list(output.glob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise ValueError(f"Expected one {component} model package")
    audit_mpk(archives[0], component)


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def execute_backbone(model, image):
    tensors = tuple(
        np.asarray(v) for v in model.execute(inputs={InputName("input"): to_afe_layout(image[None])}, use_jax=True)
    )
    if len(tensors) != 4 or any(
        v.shape != shape or v.dtype != np.float32 or not np.isfinite(v).all()
        for v, shape in zip(tensors, OUTPUT_SHAPES["backbone"], strict=True)
    ):
        raise ValueError("Unexpected quantized backbone outputs")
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
        expected = reference.run(None, {"input": image[None]})
        heads = before.run(None, {"input": image[None]})
        actual = after.run(None, decoder_feed(heads))
        (boxes, logits), (new_boxes, new_logits) = expected, actual
        scores, new_scores = (1 / (1 + np.exp(-np.clip(x, -80, 80))) for x in (logits, new_logits))
        confident = scores.max(-1) > CONFIDENT
        np.testing.assert_allclose(new_scores, scores, rtol=0, atol=SCORE_TOLERANCE, err_msg="class scores")
        np.testing.assert_allclose(
            new_boxes[confident], boxes[confident], rtol=0, atol=CONFIDENT_BOX_TOLERANCE, err_msg="confident boxes"
        )
        for name, original in zip(OUTPUTS, expected, strict=True):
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
    """Release compiler/JAX memory between phases, as the RF-DETR recipe does."""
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
    compile_model(arguments.model, arguments.build_profile, arguments.fidelity_dataset, arguments.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
