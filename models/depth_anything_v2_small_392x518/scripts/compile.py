#!/usr/bin/env python3
"""Compile a converted Depth Anything V2 Small 518x392 ONNX into a Modalix MPK and measure its numerical fidelity.

See docs/getting-started.md for setup and commands.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

import onnx
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.utils import convert_data_generator_to_iterable
from afe.ir.tensor_type import ScalarType
from afe.load.importers.general_importer import onnx_source
from calibration import HEIGHT, WIDTH, fidelity_samples, prepare_calibration_data
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    audit_float32_single_mla_mpk,
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from model_utils.fidelity import measure_fidelity
from quantize import apply_mixed_precision, bf16_regions, quantization_config, require_mixed_precision
from quantize import regions as region_operations
from sima_utils.data.data_generator import DataGenerator
from surgery import OUTPUT_SHAPE
from utils.compile_helpers import annotated_precisions

LOG = logging.getLogger("depth_anything_v2_small_392x518.compile")
MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "depth_anything_v2_small_392x518"
COMPONENT_ID = "model"


def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> tuple[Path, Any]:
    """Quantize and compile one converted graph for a build profile, returning its audited MPK and quantized model.

    A mixed build compiles only after its quantized operations kept their marked precisions, and only an MPK that
    passes the audit reaches the output directory.
    """
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    # Checks the profile's bf16_regions before any data is read.
    regions = bf16_regions(profile_id, parameters)

    input_name = str(parameters["input_name"])
    input_shape = tuple(int(value) for value in parameters["input_shape"])
    if input_shape != (1, 3, HEIGHT, WIDTH):
        raise ValueError(f"unsupported Depth Anything V2 input shape: {input_shape}")

    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"{profile_id} requires --dataset: a dataset-registry archive or an equivalent directory")
        sample_count = int(parameters["calibration_samples"])
        LOG.info("Loading %d representative calibration samples", sample_count)
        samples = prepare_calibration_data(dataset, sample_count)
        calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(input_name): samples}))

    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True, exist_ok=False)
    model_name = f"{MODEL_ID}_{profile_id}"
    with temporary_build_dir() as build_dir:
        graph = source
        marks, region_sources = {}, {}
        if regions:
            # The precision marks go on a copy, so --model stays as the conversion published it.
            converted = onnx.load(source)
            marked = apply_mixed_precision(converted, profile_id)
            marks = annotated_precisions(marked)
            if marked is converted or not marks:
                raise RuntimeError(f"{profile_id} declares BF16 regions, but apply_mixed_precision marked none")
            available = region_operations(converted)
            region_sources = {region: available[region] for region in regions}
            graph = build_dir / f"{MODEL_ID}_marked.onnx"
            onnx.save(marked, graph)

        LOG.info("Compiling graph: %s", graph)
        importer = onnx_source(str(graph), {input_name: input_shape}, {input_name: ScalarType.float32})
        try:
            quantized = load_model(importer, target=gen2_target).quantize(
                calibration_data=calibration_data,
                quantization_config=quantization_config(parameters),
                model_name=model_name,
                log_level=compiler_log_level(),
            )
            if marks:
                require_mixed_precision(quantized, marks, region_sources)
            quantized.compile(output_path=str(build_dir / "mpk"), log_level=compiler_log_level())
        except SystemExit as error:
            # The compiler can report a fatal error through SystemExit(0).
            raise RuntimeError(f"Model Compiler failed for {model_name}") from error

        compiled = find_one_mpk(build_dir / "mpk")
        # INT8 activations end in a dequantization, BF16 ones in a cast to float32.
        output_kernel = "dequantization_transform" if parameters["precision"] == "w8a8" else "cast_transform"
        audit_float32_single_mla_mpk(compiled, {input_name: input_shape}, [OUTPUT_SHAPE], output_kernel=output_kernel)
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive, quantized


def graph_for_profile(folded_graph: Path, batched_graph: Path, regions: list[str]) -> Path:
    """The converted graph a build profile compiles: BF16 regions mark the graph with batched attention projections."""
    return batched_graph if regions else folded_graph


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    folded_graph, batched_graph = arguments.models
    parameters = component_parameters(MODEL_DIR, arguments.build_profile, COMPONENT_ID)
    graph = graph_for_profile(folded_graph, batched_graph, parameters.get("bf16_regions", []))
    archive, candidate = compile_model(graph, arguments.output_dir, arguments.build_profile, arguments.dataset)
    print(f"Compiled MPK: {archive}", flush=True)

    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    samples = fidelity_samples(arguments.fidelity_dataset, selection)
    measure_fidelity(
        MODEL_DIR,
        graph,
        candidate,
        arguments.build_profile,
        samples,
        parameters["input_name"],
        ["predicted_depth"],
        arguments.output_dir,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
