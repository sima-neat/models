#!/usr/bin/env python3
r"""Compile the converted YOLO-World S graphs into two Modalix MPKs: a BF16 CLIP text encoder and a mostly INT8 image
detector.

Run it from the repository root in a Model Compiler environment (step 5 of docs/getting-started.md), on every file step
4 wrote. $calibration is the coco-2017-cal archive from step 3, or a directory whose cal2017/ folder holds at least 20
.jpg, .jpeg or .webp images.

    python models/yolo_world_s/scripts/compile.py \
        --model build/yolo_world_s/onnx/text_encoder.onnx \
        --model build/yolo_world_s/onnx/detector.onnx \
        --model build/yolo_world_s/onnx/text_calibration.onnx \
        --model build/yolo_world_s/onnx/tokenizer.json \
        --model build/yolo_world_s/onnx/token_embedding_table.npy \
        --build-profile w16a16_w8a8_mixed \
        --dataset "$calibration" \
        --output-dir build/yolo_world_s/w16a16_w8a8_mixed

The text encoder needs no calibration. The detector calibrates on 20 cal2017 images drawn with a fixed seed, each paired
with all 80 COCO prompts, and compiles from a copy marked with the profile's BF16 region; the run fails if a marked
operation lost its precision, or if an MPK leaves one MLA segment or its converted graph's float32 inputs and outputs.
The model declares no numerical fidelity, so the run draws no fidelity images. It writes,
under build/yolo_world_s/w16a16_w8a8_mixed:

    text_encoder/yolo_world_s_w16a16_w8a8_mixed_text_encoder_mpk.tar.gz
    detector/yolo_world_s_w16a16_w8a8_mixed_detector_mpk.tar.gz
    prompt_assets/token_embedding_table.npy
    prompt_assets/tokenizer.json
    compile-outputs.json

It also caches the 80 prompt embeddings as a .npy file under $YOLO_WORLD_PROMPT_CACHE, or ~/.cache/yolo-world/prompts
when that is unset. Prepare a local build for inference in docs/local-development.md lays these files out as the package
inference.py reads; the benchmarks take each MPK as an --mpk.
"""

import json
import logging
import shutil
from collections import Counter
from math import prod
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from afe.apis.defines import gen2_target
from afe.apis.loaded_net import load_model
from afe.core.configs import QuantizationPrecision
from afe.load.importers.general_importer import onnx_source
from calibration import prepare_calibration_data
from model_registry.fetch import sha256_file
from model_registry.model import conversion_outputs
from model_utils.compile import (
    audit_single_mla_mpk,
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from onnx import helper
from quantize import apply_mixed_precision, quantization_config
from surgery import (
    COMPONENTS,
    DETECTOR_GRAPH,
    DETECTOR_INPUTS,
    SLOTS,
    TEXT_CALIBRATION_GRAPH,
    TEXT_ENCODER_GRAPH,
    TEXT_INPUTS,
    TOKEN_TABLE_FILE,
    TOKENIZER_FILE,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "yolo_world_s"
# Each MPK keeps the float32 interface of its converted graph. The text encoder ends by casting its BF16 MLA result to
# one 512-value vector. The detector returns the raw DFL heads (4 sides x 16 bins) and then the class probabilities at
# strides 8, 16 and 32, in the order inference.py's GroupedByRoleProbability decoder reads them.
FLOAT32_BYTES = 4
HEAD_GRIDS = [DETECTOR_INPUTS["images"][-1] // stride for stride in (8, 16, 32)]
INTERFACES = {
    "text_encoder": {
        "input_bytes": {name: FLOAT32_BYTES * prod(shape) for name, shape in TEXT_INPUTS.items()},
        "output_bytes": [FLOAT32_BYTES * 512],
        "output_kernel": "cast_transform",
    },
    "detector": {
        "input_bytes": {name: FLOAT32_BYTES * prod(shape) for name, shape in DETECTOR_INPUTS.items()},
        "output_bytes": [FLOAT32_BYTES * grid * grid * channels for channels in (64, SLOTS) for grid in HEAD_GRIDS],
        "output_kernel": "pass_through",
    },
}


def compile_model(converted, output, profile_id, dataset=None):
    """Compile each component from the conversion outputs, keyed by file name, and return compile-outputs.json."""
    parameters = {component: component_parameters(MODEL_DIR, profile_id, component) for component in COMPONENTS}
    text, detector = parameters["text_encoder"], parameters["detector"]
    if text.get("precision", "w16a16") != "w16a16" or text.get("context_tokens", 77) != 77:
        raise ValueError("the text encoder uses BF16 and a 77-token context")
    if (detector["precision"], detector["prompt_slots"]) != ("w8a8", 80):
        raise ValueError("this recipe requires a W8A8 detector with 80 prompt slots")

    # Checks the profile's bf16_regions; the converted detector stays unmarked.
    marked_detector = apply_mixed_precision(onnx.load(converted[DETECTOR_GRAPH]), profile_id)
    marks = {"detector": annotated_precisions(marked_detector)}

    if "calibration_samples" in detector and dataset is None:
        raise ValueError("the detector requires --dataset: a dataset-registry archive or an equivalent directory")

    output.mkdir(parents=True, exist_ok=False)
    table = np.load(converted[TOKEN_TABLE_FILE], allow_pickle=False)
    manifest = {
        "model_id": MODEL_ID,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": [],
        "derived_graphs": [],
    }

    def create_text_calibrator():
        """The quantized BF16 text graph that encodes the calibration prompts in rows."""
        loaded = load_model(
            onnx_source(str(converted[TEXT_CALIBRATION_GRAPH]), layout="NCHW", flexible_batch_size=False),
            target=gen2_target,
        )

        return loaded.quantize(
            calibration_data=None,
            quantization_config=quantization_config(text),
            model_name="yolo_world_text_calibration",
            log_level=compiler_log_level(),
        )

    with temporary_build_dir() as build:
        graphs = {"text_encoder": converted[TEXT_ENCODER_GRAPH], "detector": converted[DETECTOR_GRAPH]}
        if detector.get("bf16_regions"):
            # The detector compiles from a marked copy under its declared name, whatever the converted file is called.
            graphs["detector"] = build / DETECTOR_GRAPH
            onnx.save(marked_detector, graphs["detector"])

        for component in COMPONENTS:
            name = f"{MODEL_ID}_{profile_id}_{component}"
            graph = graphs[component]
            manifest["derived_graphs"].append({"component_id": component, "sha256": sha256_file(graph)[0]})

            loaded = load_model(onnx_source(str(graph), layout="NCHW", flexible_batch_size=False), target=gen2_target)

            calibration_data = None
            if "calibration_samples" in parameters[component]:
                calibration_data = prepare_calibration_data(
                    dataset,
                    int(parameters[component]["calibration_samples"]),
                    converted[TEXT_CALIBRATION_GRAPH],
                    converted[TOKENIZER_FILE],
                    table,
                    create_text_calibrator,
                )

            quantized = loaded.quantize(
                calibration_data=calibration_data,
                quantization_config=quantization_config(parameters[component]),
                model_name=name,
                log_level=compiler_log_level(),
            )
            if marks.get(component):
                _check_precision(quantized, marks[component])

            quantized.compile(
                output_path=str(build / component),
                log_level=compiler_log_level(),
                layer_norm_use_fp32_intermediates=True,
            )

            archive = find_one_mpk(build / component)
            audit_single_mla_mpk(archive, **INTERFACES[component])

            destination = output / component
            destination.mkdir()
            shutil.copyfile(archive, destination / archive.name)
            manifest["outputs"].append(
                {
                    "component_id": component,
                    "mpk_path": f"{component}/{archive.name}",
                    "mpk_sha256": sha256_file(destination / archive.name)[0],
                }
            )

    return write_compile_outputs(output, manifest, converted)


def main():
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO)

    # Keyed by declared name: a resolved path may be a content-addressed file without it.
    converted = dict(zip(conversion_outputs(MODEL_DIR), arguments.models, strict=True))
    manifest = compile_model(converted, arguments.output_dir, arguments.build_profile, arguments.dataset)
    print(f"Compile outputs: {manifest}", flush=True)

    return 0


def annotated_precisions(graph: onnx.ModelProto) -> dict[str, str]:
    """The precision each AnnotatePrecision node gives the operation that produces its input, by operation name.

    The BF16 annotation of the text_embeddings input names no operation, so it is left out: the check below matches
    AFE operations to source operations only.
    """
    producers = {value: node.name for node in graph.graph.node for value in node.output}

    return {
        producers[node.input[0]]: helper.get_attribute_value(attribute).decode()
        for node in graph.graph.node
        if node.op_type == "AnnotatePrecision" and node.input[0] in producers
        for attribute in node.attribute
        if attribute.name == "precision"
    }


def _check_precision(quantized: Any, marks: dict[str, str]) -> None:
    """Fail when AFE quantized a marked detector operation at another precision, or matched no BF16 mark at all.

    Each AFE operation is matched to the marks of the source operations it names. An operation AFE fused from
    sources on both sides of a region boundary must take one of their precisions; one with sources on one side must
    take that side's precision.
    """
    matched, mismatches = Counter(), []
    for node in quantized._net.iter_nodes_recursive():
        config = getattr(node.ir, "quant_config", None)
        if config is None or config.quantization_precision.value is None:
            continue

        marked = {QuantizationPrecision(marks[name]) for name in node.source_node_names or () if name in marks}
        if not marked:
            continue

        precision = config.quantization_precision.value
        if precision in marked:
            matched[precision.value] += 1
            continue
        mismatches.append(
            f"{node.name} ({type(node.ir.operation).__name__}): {getattr(precision, 'value', '-')}, "
            f"expected {sorted(item.value for item in marked)} from {node.source_node_names}"
        )

    if mismatches:
        raise RuntimeError("Detector operations did not quantize at their marked precision:\n" + "\n".join(mismatches))

    # A region no AFE operation names would otherwise pass unchecked.
    if not matched[QuantizationPrecision.BFLOAT_16.value]:
        raise RuntimeError(f"no quantized detector operation came from a BF16-marked source operation: {dict(matched)}")

    logging.info("Quantized detector operations matched to marks: %s", dict(matched))


def write_compile_outputs(output: Path, manifest: dict[str, Any], converted: dict[str, Path]) -> Path:
    """Copy the prompt assets inference.py reads beside the MPKs, record them, and write compile-outputs.json."""
    assets = output / "prompt_assets"
    assets.mkdir()
    manifest["runtime_files"] = []
    for name in (TOKEN_TABLE_FILE, TOKENIZER_FILE):
        destination = assets / name
        shutil.copyfile(converted[name], destination)
        manifest["runtime_files"].append(
            {
                "path": destination.relative_to(output).as_posix(),
                "sha256": sha256_file(destination)[0],
            }
        )

    manifest_path = output / "compile-outputs.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return manifest_path


if __name__ == "__main__":
    raise SystemExit(main())
