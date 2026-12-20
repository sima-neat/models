#!/usr/bin/env python3
r"""Compile the converted D-FINE Nano backbone and decoder ONNX into one Modalix MPK each, and measure the quantized
pipeline's fidelity.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the two graphs the conversion wrote (step 4). $calibration is the coco-2017-cal archive
that step 3 fetches, or a directory. The build draws from its .jpg, .jpeg and .webp images under cal2017/, at any
depth, or from all of them when it has no cal2017/, and needs at least 55 of those. Pass it as both datasets: the
build shuffles those image names with seed 42, calibrates on positions 0 to 19 and compares fidelity on positions 50
to 54, and stops if the two paths differ.

    python models/dfine_n/scripts/compile.py \
        --model build/dfine_n/onnx/backbone.onnx \
        --model build/dfine_n/onnx/decoder.onnx \
        --build-profile w8a8_mixed_w16a16 \
        --dataset "$calibration" \
        --fidelity-dataset "$calibration" \
        --output-dir build/dfine_n/w8a8_mixed_w16a16

Each phase runs in its own process. Only the W8A8 backbone calibrates. It compiles from a copy with BF16 regions marked
by quantize.apply_mixed_precision, and the build stops unless both BF16 and INT8 convolutions remain. The W16A16 decoder
skips calibration. The run writes, under build/dfine_n/w8a8_mixed_w16a16:

    backbone/dfine_n_w8a8_mixed_w16a16_backbone_mpk.tar.gz
    decoder/dfine_n_w8a8_mixed_w16a16_decoder_mpk.tar.gz
    fidelity.json
    compile-outputs.json

Prepare a local build for inference in docs/local-development.md lays these files out as the package inference.py reads,
and the benchmarks take each MPK as an --mpk. w16a16 calibrates nothing and needs only --fidelity-dataset. Fidelity is
diagnostic, because quantization can reorder the selected queries; COCO evaluation is the task gate.
"""

from __future__ import annotations

import json
import logging
import math
import multiprocessing
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from afe.apis.defines import InputName
from afe.apis.loaded_net import load_model
from afe.core.configs import QuantizationPrecision
from afe.load.importers.general_importer import onnx_source
from calibration import (
    calibration_names,
    decoder_inputs,
    load_images,
    prepare_calibration_data,
    select_images,
    to_afe_layout,
)
from model_registry.fetch import sha256_file
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    find_one_mpk,
    parse_arguments,
    read_mpk_manifest,
    temporary_build_dir,
)
from model_utils.fidelity import write_fidelity_report
from quantize import COMPONENTS, apply_mixed_precision, calibrates, profile_parameters, quantization_config
from surgery import BACKBONE_OUTPUTS, DECODER_INPUTS, INPUT_SHAPE, OUTPUTS

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "dfine_n"
SHAPES = {"backbone": {"input": INPUT_SHAPE}, "decoder": DECODER_INPUTS}
OUTPUT_SHAPES = {"backbone": tuple(BACKBONE_OUTPUTS.values()), "decoder": tuple(OUTPUTS.values())}


def compile_model(backbone_source, decoder_graph, profile, dataset, fidelity_dataset, output_dir):
    metadata = load_metadata(MODEL_DIR)
    parameters = profile_parameters(metadata, profile)
    selection = metadata["numerical_fidelity"]["selection"]
    calibration = calibration_names(parameters, dataset, fidelity_dataset, selection)
    evaluation_names = select_images(fidelity_dataset, selection["seed"], selection["offset"], selection["samples"])
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    with temporary_build_dir() as work:
        # A mixed build profile compiles a marked copy of the backbone, so the converted file stays as published.
        backbone_graph = (
            work / "graphs" / "backbone.onnx" if "bf16_regions" in parameters["backbone"] else backbone_source
        )
        run_phase(
            prepare_phase,
            backbone_source=backbone_source,
            decoder_graph=decoder_graph,
            backbone_graph=backbone_graph,
            dataset=fidelity_dataset,
            evaluation_names=evaluation_names,
            work=work,
            profile=profile,
            parameters=parameters["backbone"],
        )
        if backbone_graph != backbone_source and not backbone_graph.is_file():
            raise RuntimeError("graph preparation wrote no marked backbone")
        run_phase(
            backbone_phase,
            graph=backbone_graph,
            profile=profile,
            parameters=parameters["backbone"],
            dataset=fidelity_dataset,
            calibration_images=calibration,
            evaluation_names=evaluation_names,
            work=work,
        )
        run_phase(decoder_phase, graph=decoder_graph, profile=profile, parameters=parameters["decoder"], work=work)
        output_dir.mkdir(parents=True)
        outputs = []
        for name in COMPONENTS:
            archive = find_one_mpk(work / name)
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
                {"component_id": name, "sha256": sha256_file(graph)[0]}
                for name, graph in zip(COMPONENTS, (backbone_graph, decoder_graph), strict=True)
            ],
        }
        (output_dir / "compile-outputs.json").write_text(json.dumps(document, indent=2) + "\n")
    return {entry["component_id"]: output_dir / entry["mpk_path"] for entry in outputs}


def main():
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    backbone_graph, decoder_graph = arguments.models
    archives = compile_model(
        backbone_graph,
        decoder_graph,
        arguments.build_profile,
        arguments.dataset,
        arguments.fidelity_dataset,
        arguments.output_dir,
    )
    for component, archive in archives.items():
        print(f"Compiled {component} MPK: {archive}", flush=True)
    return 0


def quantize_component(graph, name, parameters, data):
    """Quantize one component; data is its calibration stream, or None when it skips calibration."""
    loaded = load_model(onnx_source(str(graph), layout="NCHW"))
    quantized = loaded.quantize(
        calibration_data=data,
        quantization_config=quantization_config(parameters),
        model_name=name,
        log_level=compiler_log_level(),
    )
    if "bf16_regions" in parameters:
        require_mixed_precision(quantized)
    return quantized


def require_mixed_precision(quantized):
    """Check applied arithmetic, not only annotations, as RF-DETR does.

    Ignore placeholders and adapters: INT8 ingress does not prove an INT8
    convolution survived AFE's precision propagation and fusion.
    """
    counts = Counter(
        node.ir.quant_config.quantization_precision.value
        for node in quantized._net.iter_nodes_recursive()
        if type(getattr(node.ir, "operation", None)).__name__ == "ConvAddActivationOp"
        and getattr(node.ir, "quant_config", None) is not None
    )
    logging.info("Mixed backbone convolution precisions: %s", dict(counts))
    if not counts[QuantizationPrecision.BFLOAT_16] or not counts[QuantizationPrecision.INT_8]:
        raise RuntimeError(f"Expected BF16 and INT8 convolutions in the mixed backbone, found {dict(counts)}")


def compile_component(model, root, component):
    output = root / component
    output.mkdir()
    model.compile(output_path=str(output), log_level=compiler_log_level())
    audit_mpk(find_one_mpk(output), component)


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


def prepare_phase(backbone_source, decoder_graph, backbone_graph, dataset, evaluation_names, work, profile, parameters):
    """Save the converted graphs' outputs on the fidelity images as the reference.

    Then, for a mixed build profile, save a marked copy of the converted backbone to backbone_graph.
    """
    before, after = session(backbone_source), session(decoder_graph)
    values = {name: [] for name in OUTPUTS}
    for image in load_images(dataset, evaluation_names):
        heads = before.run(None, {"input": image[None]})
        for name, value in zip(OUTPUTS, after.run(None, decoder_feed(heads)), strict=True):
            values[name].append(value[0])
    np.savez(work / "reference.npz", **{k: np.stack(v) for k, v in values.items()})
    if "bf16_regions" in parameters:
        source = onnx.load(backbone_source)
        marked = apply_mixed_precision(source, profile)
        if marked is source:
            raise RuntimeError(f"apply_mixed_precision marked none of the {profile} backbone")
        backbone_graph.parent.mkdir()
        onnx.save(marked, backbone_graph)


def backbone_phase(graph, profile, parameters, dataset, calibration_images, evaluation_names, work):
    """Quantize and compile the backbone, saving its outputs for the decoder phase's fidelity check."""
    data = prepare_calibration_data(dataset, calibration_images, "input") if calibrates(parameters) else None
    model = quantize_component(graph, f"{MODEL_ID}_{profile}_backbone", parameters, data)
    evaluation = {name: [] for name in BACKBONE_OUTPUTS}
    for image in load_images(dataset, evaluation_names):
        for key, value in zip(BACKBONE_OUTPUTS, execute_backbone(model, image), strict=True):
            # AFE may recycle output storage between executions.
            evaluation[key].append(value[0].copy())
    np.savez(work / "backbone-evaluation.npz", **{k: np.stack(v) for k, v in evaluation.items()})
    compile_component(model, work, "backbone")


def decoder_phase(graph, profile, parameters, work):
    model = quantize_component(graph, f"{MODEL_ID}_{profile}_decoder", parameters, None)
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
        reference="Converted backbone ONNX -> CPU Top300/Gather -> converted decoder ONNX (ONNX Runtime)",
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


def audit_mpk(archive, component):
    """Check hardware placement and the public ABI, not incidental adapter topology."""
    names, manifest = read_mpk_manifest(archive)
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


if __name__ == "__main__":
    raise SystemExit(main())
