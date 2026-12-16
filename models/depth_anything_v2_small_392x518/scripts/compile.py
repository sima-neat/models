#!/usr/bin/env python3
"""Compile a converted Depth Anything V2 Small ONNX, which convert.py folded, into a Modalix MPK and measure its
numerical fidelity."""

from __future__ import annotations

import json
import logging
import math
import os
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import onnx
from afe.apis.defines import (
    CalibrationMethod,
    QuantizationParams,
    SkipCalibration,
    bfloat16_scheme,
    gen2_target,
    quantization_scheme,
)
from afe.apis.loaded_net import load_model
from afe.apis.model import Model as AfeModel
from afe.core.utils import convert_data_generator_to_iterable
from afe.ir.tensor_type import ScalarType
from afe.load.importers.general_importer import onnx_source
from calibration import HEIGHT, WIDTH, calibration_samples, fidelity_names, preprocess_image, read_images
from model_registry.compile_script import compiler_log_level, component_parameters, parse_arguments
from model_registry.fidelity import compare_with_onnx, write_fidelity_report
from model_registry.model import load_model as load_metadata
from precision import annotate_bf16_regions
from sima_utils.data.data_generator import DataGenerator

LOG = logging.getLogger("depth_anything_v2_small_392x518.compile")
MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "depth_anything_v2_small_392x518"
COMPONENT_ID = "model"


def quantization(precision: str) -> QuantizationParams:
    if precision not in {"w16a16", "w8a8", "w8a16"}:
        raise ValueError(f"unsupported precision: {precision}")
    return QuantizationParams(
        calibration_method=CalibrationMethod.from_str("mse") if precision == "w8a8" else SkipCalibration(),
        activation_quantization_scheme=(
            quantization_scheme(asymmetric=True, per_channel=False, bits=8)
            if precision == "w8a8"
            else bfloat16_scheme()
        ),
        weight_quantization_scheme=(
            bfloat16_scheme()
            if precision == "w16a16"
            else quantization_scheme(asymmetric=False, per_channel=True, bits=8)
        ),
        per_token_quant=precision == "w8a16",
    )


def audit_mpk(archive: Path) -> None:
    """Require one MLA segment, I/O transforms, and the full-resolution float32 depth output."""
    with tarfile.open(archive, "r:gz") as stream:
        names = stream.getnames()
        manifests = [name for name in names if name.endswith("_mpk.json")]
        if len(manifests) != 1:
            raise RuntimeError("expected one MPK manifest")
        manifest = json.load(stream.extractfile(manifests[0]))
    plugins = sorted(manifest["plugins"], key=lambda plugin: plugin["sequence"])
    processors = [str(plugin.get("processor", "")).upper() for plugin in plugins]
    if processors.count("MLA") != 1 or set(processors) - {"MLA", "EV74"}:
        raise RuntimeError(f"expected one MLA segment and I/O transforms, found {processors}")
    if len([name for name in names if name.endswith(".elf")]) != 1 or any(".so" in name for name in names):
        raise RuntimeError("expected one ELF without host-compute libraries")
    input_bytes = math.prod((1, 3, HEIGHT, WIDTH)) * 4
    if [(value["name"], value["size"]) for value in manifest["input_nodes"]] != [("pixel_values", input_bytes)]:
        raise RuntimeError("unexpected MPK image input")
    if [value["size"] for value in plugins[-1]["output_nodes"]] != [HEIGHT * WIDTH * 4]:
        raise RuntimeError("expected one float32 depth map")


def graph_for_profile(folded_graph: Path, batched_graph: Path, bf16_regions: list[str]) -> Path:
    """The converted graph a build profile compiles: BF16 regions mark the graph with batched attention projections."""
    return batched_graph if bf16_regions else folded_graph


def compile_model(source: Path, component_dir: Path, variant_id: str, dataset: Path | None) -> AfeModel:
    parameters = component_parameters(MODEL_DIR, variant_id, COMPONENT_ID)
    precision = parameters["precision"]
    bf16_regions = parameters.get("bf16_regions", [])
    if bf16_regions and precision != "w8a8":
        raise ValueError("BF16 regions require W8A8 base precision")
    if bool(bf16_regions) != ("mixed" in variant_id.split("_")):
        raise ValueError("a build profile must have the mixed token exactly when it has BF16 regions")
    config = quantization(precision)

    input_name = str(parameters["input_name"])
    input_shape = tuple(int(value) for value in parameters["input_shape"])
    if input_shape != (1, 3, HEIGHT, WIDTH):
        raise ValueError(f"unsupported Depth Anything V2 input shape: {input_shape}")

    data = None
    if precision == "w8a8":
        if dataset is None:
            raise ValueError("the INT8 variant requires --dataset from dataset-registry")
        sample_count = int(parameters["calibration_samples"])
        LOG.info("Loading %d representative calibration samples", sample_count)
        samples = calibration_samples(dataset, sample_count)
        data = convert_data_generator_to_iterable(DataGenerator({input_name: samples}))

    component_dir.mkdir(parents=True, exist_ok=False)
    model_name = f"{MODEL_ID}_{variant_id}"
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        graph = source
        if bf16_regions:
            # The precision marks go on a copy, so --model stays as the conversion published it.
            marked = onnx.load(source)
            annotate_bf16_regions(marked, bf16_regions)
            graph = Path(temporary) / f"{MODEL_ID}_marked.onnx"
            onnx.save(marked, graph)
        LOG.info("Compiling graph: %s", graph)
        importer = onnx_source(str(graph), {input_name: input_shape}, {input_name: ScalarType.float32})
        try:
            quantized = load_model(importer, target=gen2_target).quantize(
                calibration_data=data,
                quantization_config=config,
                model_name=model_name,
                log_level=compiler_log_level(),
            )
            quantized.compile(output_path=str(component_dir), log_level=compiler_log_level())
        except SystemExit as error:
            # The compiler can report a fatal error through SystemExit(0).
            raise RuntimeError(f"Model Compiler failed for {model_name}") from error

    archives = sorted(component_dir.glob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected exactly one MPK archive, found {len(archives)} in {component_dir}")
    audit_mpk(archives[0])
    LOG.info("Compiled MPK: %s", archives[0])
    return quantized


def fidelity_samples(dataset: Path) -> list[np.ndarray]:
    """The preprocessed validation images model.yaml declares for the fidelity comparison."""
    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    names = fidelity_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    images = read_images(dataset, names)
    return [preprocess_image(images[name]) for name in names]


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    folded_graph, batched_graph = arguments.models
    parameters = component_parameters(MODEL_DIR, arguments.build_profile, COMPONENT_ID)
    graph = graph_for_profile(folded_graph, batched_graph, parameters.get("bf16_regions", []))
    component_dir = arguments.output_dir / COMPONENT_ID
    candidate = compile_model(graph, component_dir, arguments.build_profile, arguments.dataset)
    compared = compare_with_onnx(
        graph, candidate, fidelity_samples(arguments.fidelity_dataset), parameters["input_name"], ["predicted_depth"]
    )
    write_fidelity_report(MODEL_DIR, arguments.build_profile, compared, arguments.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
