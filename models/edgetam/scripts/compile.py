#!/usr/bin/env python3
r"""Quantize EdgeTAM's four converted per-frame graphs and compile each into a Modalix MPK.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the four graphs the conversion wrote (step 4). Pass them in conversion.outputs order.
$calibration is the davis-2017-cal archive that step 3 fetches, or its extracted davis directory with cal.txt, the
cal/<sequence>/ frames and the annotations/<sequence>/ masks.

    python models/edgetam/scripts/compile.py \
        --model build/edgetam/onnx/image_encoder.onnx \
        --model build/edgetam/onnx/memory_attention.onnx \
        --model build/edgetam/onnx/mask_decoder.onnx \
        --model build/edgetam/onnx/memory_encoder.onnx \
        --build-profile w16a16_w8a16_w16a16_w8a8 \
        --dataset "$calibration" \
        --output-dir build/edgetam/w16a16_w8a16_w16a16_w8a8

calibration.py tracks one object through each of 12 seeded cal sequences with the FP32 graphs. Every component
calibrates on 20 of its inputs from the first 11 clips, and the run prints each quantized component's agreement with
FP32 on 8 frames of the 12th. A W16A16 image encoder runs its GELUs as INT8 lookup tables, marked by
quantize.apply_mixed_precision on a copy of its graph. Each component quantizes and compiles in its own process. Once
all four have passed their checks, the run writes, under build/edgetam/w16a16_w8a16_w16a16_w8a8:

    image_encoder/edgetam_w16a16_w8a16_w16a16_w8a8_image_encoder_mpk.tar.gz
    memory_attention/edgetam_w16a16_w8a16_w16a16_w8a8_memory_attention_mpk.tar.gz
    mask_decoder/edgetam_w16a16_w8a16_w16a16_w8a8_mask_decoder_mpk.tar.gz
    memory_encoder/edgetam_w16a16_w8a16_w16a16_w8a8_memory_encoder_mpk.tar.gz
    compile-outputs.json

Prepare a local build for inference in docs/local-development.md lays these files out as the package inference.py reads,
and the benchmarks take each MPK as an --mpk.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.configs import QuantizationPrecision
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import CalibrationSet, channels_last, prepare_calibration_data
from model_utils.compile import compiler_log_level, find_one_mpk, parse_arguments, temporary_build_dir
from quantize import INT8_GELUS, apply_mixed_precision, int8_gelus, quantization_config
from sima_utils.data.data_generator import DataGenerator
from surgery import COMPONENTS, INTERFACES
from utils.compile_helpers import (
    annotated_precisions,
    audit_mpk,
    channels_first,
    check_profile_id,
    cosine,
    profile_parameters,
    reference_outputs,
    run_in_subprocess,
    save_calibration_sets,
    save_outputs,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "edgetam"
# Cal sequences tracked for calibration, the first frame of each prompted. The last one only checks the quantized
# components, on CHECK_FRAMES of its frames, and is not calibrated on.
CALIBRATION_CLIPS = 12
CHECK_FRAMES = 8


def compile_model(graphs: dict[str, Path], output_dir: Path, profile_id: str, dataset: Path | None) -> dict[str, Path]:
    """Track the calibration clips, then quantize, check and compile each component in its own process, in
    COMPONENTS order; return each component's audited MPK."""
    parameters = profile_parameters(MODEL_DIR, profile_id)
    check_profile_id(profile_id, parameters)
    if dataset is None:
        raise ValueError(
            "every EdgeTAM component calibrates; pass --dataset, the davis-2017-cal archive or its extracted directory"
        )
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    sample_counts = {component: int(parameters[component]["calibration_samples"]) for component in COMPONENTS}
    with temporary_build_dir() as build_dir:
        calibration_paths = save_calibration_sets(
            graphs, dataset, CALIBRATION_CLIPS, sample_counts, CHECK_FRAMES, build_dir
        )

        # A component whose GELUs run in INT8 compiles a marked copy of its graph.
        compiled_graphs = {
            component: build_dir / f"{component}-annotated.onnx"
            if int8_gelus(component, parameters[component])
            else graphs[component]
            for component in COMPONENTS
        }
        for component in COMPONENTS:
            run_in_subprocess(
                compile_component,
                component,
                graph=graphs[component],
                compiled_graph=compiled_graphs[component],
                profile_id=profile_id,
                parameters=parameters[component],
                calibration_path=calibration_paths[component],
                build_dir=build_dir,
            )

        return save_outputs(build_dir, output_dir, MODEL_ID, profile_id, compiled_graphs)


def compile_component(
    component: str,
    graph: Path,
    compiled_graph: Path,
    profile_id: str,
    parameters: dict[str, Any],
    calibration_path: Path,
    build_dir: Path,
) -> None:
    """Quantize one component, compare it with its FP32 graph, compile it into build_dir and audit its MPK.

    The four components follow this one recipe. The mixed image encoder alone compiles a marked copy of its graph.
    """
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    calibration = CalibrationSet.load(calibration_path)

    if int8_gelus(component, parameters):
        mark_int8_gelus(component, graph, compiled_graph, profile_id)

    quantized = quantize_component(component, compiled_graph, profile_id, parameters, calibration.samples)
    if int8_gelus(component, parameters):
        require_int8_gelus(quantized, component)

    compare_with_fp32(quantized, component, graph, calibration.checks)

    component_dir = build_dir / component
    component_dir.mkdir()
    quantized.compile(output_path=str(component_dir), log_level=compiler_log_level())
    audit_mpk(find_one_mpk(component_dir), component)


def mark_int8_gelus(component: str, graph: Path, marked_graph: Path, profile_id: str) -> None:
    """Write a copy of the converted graph with its GELUs marked INT8, for the compiler alone."""
    converted = onnx.load(graph)
    marked = apply_mixed_precision(converted, profile_id)
    if marked is converted:
        raise RuntimeError(f"{profile_id} runs the {component} GELUs in INT8, but none were marked")

    onnx.save(marked, marked_graph)
    marks = annotated_precisions(marked)
    print(f"Marked {marks['int8']} {component} GELUs INT8 and the {marks['bfloat16']} operations after them BF16")


def quantize_component(
    component: str,
    graph: Path,
    profile_id: str,
    parameters: dict[str, Any],
    samples: list[dict[str, np.ndarray]],
) -> Any:
    """Import the graph the component compiles and quantize it on its calibration samples."""
    importer = onnx_source(
        str(graph),
        shape_dict={name: tuple(shape) for name, shape in INTERFACES[component]["inputs"].items()},
        layout="NCHW",
        flexible_batch_size=False,
    )
    arrays = prepare_calibration_data(component, samples)
    calibration_data = convert_data_generator_to_iterable(
        DataGenerator({InputName(name): values for name, values in arrays.items()})
    )

    print(f"Quantizing {component} as {parameters['precision']} with {len(samples)} samples", flush=True)
    return load_model(importer, target=gen2_target).quantize(
        calibration_data=calibration_data,
        quantization_config=quantization_config(parameters),
        model_name=f"{MODEL_ID}_{profile_id}_{component}",
        log_level=compiler_log_level(),
    )


def require_int8_gelus(quantized: Any, component: str) -> None:
    """Fail unless every listed GELU runs in INT8; ignored annotations would silently build the BF16 erf."""
    gelus = sum(
        getattr(node.ir, "quant_config", None) is not None
        and type(node.ir.operation).__name__ == "GeluOp"
        and node.ir.quant_config.quantization_precision.value == QuantizationPrecision.INT_8
        for node in quantized._net.iter_nodes_recursive()
    )
    if gelus != INT8_GELUS[component][1]:
        raise RuntimeError(f"{gelus} of {INT8_GELUS[component][1]} {component} GELUs run in INT8")


def compare_with_fp32(quantized: Any, component: str, graph: Path, checks: list[dict[str, np.ndarray]]) -> None:
    """Print each quantized output's cosine with the FP32 graph's on the check clip; fail when one is not finite.

    The cosine is a diagnostic of one component on FP32 inputs. accuracy.py measures what the build profile's
    components do together.
    """
    outputs = INTERFACES[component]["outputs"]
    expected = reference_outputs(graph, list(outputs), checks)

    actual = {name: [] for name in outputs}
    for feeds in checks:
        inputs = {InputName(name): channels_last(value) for name, value in feeds.items()}
        # JAX execution: the TensorFlow kernels of fast_mode have no CPU AvgPool3D, which the image encoder needs.
        values = quantized.execute(inputs=inputs, use_jax=True)
        for (name, shape), value in zip(outputs.items(), values):
            actual[name].append(channels_first(value, shape))

    similarity = {name: cosine(expected[name], np.stack(actual[name])) for name in outputs}
    print(f"{component} quantized/FP32 cosine on the check clip: {similarity}", flush=True)
    if not all(np.isfinite(value) for value in similarity.values()):
        raise RuntimeError(f"{component} quantized outputs are not finite on the check clip: {similarity}")


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    # parse_arguments returns the graphs in conversion.outputs order, which is COMPONENTS order.
    graphs = dict(zip(COMPONENTS, arguments.models, strict=True))

    archives = compile_model(graphs, arguments.output_dir, arguments.build_profile, arguments.dataset)
    for component, archive in archives.items():
        print(f"Compiled {component} MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
