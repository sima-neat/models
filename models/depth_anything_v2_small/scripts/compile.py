#!/usr/bin/env python3
r"""Compile a converted Depth Anything V2 Small ONNX, which convert.py folded, into a Modalix MPK and measure its
numerical fidelity.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the two graphs the conversion wrote (step 4). $calibration is the nyu-depth-v2-cal archive
that step 3 fetches, or a directory with at least 10 rgb_*.jpg images in a cal/ folder: calibration takes the first 10
in sorted order. $fidelity is the nyu-depth-v2 val archive (dataset-registry resolve nyu-depth-v2 --variant val), or a
directory with at least 5 rgb_*.jpg images in a test/ folder: fidelity compares images 0 to 4 of their seeded shuffle.

    python models/depth_anything_v2_small/scripts/compile.py \
        --model build/depth_anything_v2_small/onnx/model.onnx \
        --model build/depth_anything_v2_small/onnx/model_batched.onnx \
        --build-profile w8a8_mixed \
        --dataset "$calibration" \
        --fidelity-dataset "$fidelity" \
        --output-dir build/depth_anything_v2_small/w8a8_mixed

w8a8_mixed marks its BF16 regions on a copy of model_batched.onnx and stops unless the quantized operations kept their
marked precisions. It writes

    build/depth_anything_v2_small/w8a8_mixed/model/depth_anything_v2_small_w8a8_mixed_mpk.tar.gz
    build/depth_anything_v2_small/w8a8_mixed/fidelity.json

inference.py reads the model folder as the package, and the benchmarks take the MPK as --mpk. w16a16 and w8a16 compile
model.onnx and read no calibration images: leave out --dataset and use a fresh output directory.
"""

from __future__ import annotations

import logging
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from afe.apis.defines import gen2_target
from afe.apis.loaded_net import load_model
from afe.core.configs import QuantizationPrecision
from afe.ir.tensor_type import ScalarType
from afe.load.importers.general_importer import onnx_source
from calibration import HEIGHT, WIDTH, fidelity_names, prepare_calibration_data, preprocess_image, read_images
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    read_mpk_manifest,
    temporary_build_dir,
)
from model_utils.fidelity import compare_with_onnx, write_fidelity_report
from onnx import helper
from quantize import apply_mixed_precision, bf16_regions, quantization_config
from quantize import regions as region_operations

LOG = logging.getLogger("depth_anything_v2_small.compile")
MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "depth_anything_v2_small"
COMPONENT_ID = "model"


def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> tuple[Path, Any]:
    """Quantize and compile one converted graph for a build profile; return its audited MPK and quantized model.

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
        calibration_data = prepare_calibration_data(dataset, sample_count, input_name)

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
                _check_precision(quantized, marks, region_sources)
            quantized.compile(output_path=str(build_dir / "mpk"), log_level=compiler_log_level())
        except SystemExit as error:
            # The compiler can report a fatal error through SystemExit(0).
            raise RuntimeError(f"Model Compiler failed for {model_name}") from error

        compiled = find_one_mpk(build_dir / "mpk")
        audit_mpk(compiled)
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive, quantized


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    folded_graph, batched_graph = arguments.models
    parameters = component_parameters(MODEL_DIR, arguments.build_profile, COMPONENT_ID)
    graph = graph_for_profile(folded_graph, batched_graph, parameters.get("bf16_regions", []))
    archive, candidate = compile_model(graph, arguments.output_dir, arguments.build_profile, arguments.dataset)
    print(f"Compiled MPK: {archive}", flush=True)

    compared = compare_with_onnx(
        graph, candidate, fidelity_samples(arguments.fidelity_dataset), parameters["input_name"], ["predicted_depth"]
    )
    write_fidelity_report(MODEL_DIR, arguments.build_profile, compared, arguments.output_dir)
    return 0


def graph_for_profile(folded_graph: Path, batched_graph: Path, regions: list[str]) -> Path:
    """The converted graph a build profile compiles: BF16 regions mark the graph with batched attention projections."""
    return batched_graph if regions else folded_graph


def fidelity_samples(dataset: Path) -> list[np.ndarray]:
    """The preprocessed validation images model.yaml declares for the fidelity comparison."""
    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    names = fidelity_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    images = read_images(dataset, names)
    return [preprocess_image(images[name]) for name in names]


def annotated_precisions(graph: onnx.ModelProto) -> dict[str, str]:
    """The precision each AnnotatePrecision node in graph gives the operation that produces its input, by name."""
    producers = {value: node.name for node in graph.graph.node for value in node.output}
    return {
        producers[node.input[0]]: helper.get_attribute_value(attribute).decode()
        for node in graph.graph.node
        if node.op_type == "AnnotatePrecision"
        for attribute in node.attribute
        if attribute.name == "precision"
    }


def _check_precision(quantized: Any, marks: dict[str, str], region_sources: dict[str, set[str]]) -> None:
    """Fail when AFE quantized a marked operation at another precision, or kept no operation of a region BF16.

    Each quantized operation is matched to the marks of the source operations it names. One AFE fused from sources
    on both sides of a region boundary may take either precision; one with sources on one side must take that side's
    precision. Operations without a precision of their own, such as layout operations, are not checked.
    """
    matched, kept_bf16, mismatches = Counter(), set(), []
    for node in quantized._net.iter_nodes_recursive():
        config = getattr(node.ir, "quant_config", None)
        precision = getattr(getattr(config, "quantization_precision", None), "value", None)
        if not isinstance(precision, QuantizationPrecision):
            continue

        sources = set(node.source_node_names or ())
        marked = {QuantizationPrecision(marks[name]) for name in sources if name in marks}
        if not marked:
            continue
        if precision not in marked:
            mismatches.append(
                f"{node.name} ({type(node.ir.operation).__name__}): {precision.value}, "
                f"expected {sorted(item.value for item in marked)} from {node.source_node_names}"
            )
            continue

        matched[precision.value] += 1
        # Only an operation whose marked sources are all BF16 shows that its region stayed BF16.
        if marked == {QuantizationPrecision.BFLOAT_16}:
            kept_bf16.update(region for region, names in region_sources.items() if sources & names)

    if mismatches:
        raise RuntimeError("Operations did not quantize at their marked precision:\n" + "\n".join(mismatches))

    # A region whose operations AFE renamed or lowered without naming their sources would otherwise pass unchecked.
    missing = sorted(set(region_sources) - kept_bf16)
    if missing:
        raise RuntimeError(f"no quantized operation of BF16 regions {missing} kept BF16: {dict(matched)}")

    LOG.info("Quantized operations matched to precision marks: %s", dict(matched))


def audit_mpk(archive: Path) -> None:
    """Require one MLA segment, I/O transforms, and the full-resolution float32 depth output."""
    names, manifest = read_mpk_manifest(archive)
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


if __name__ == "__main__":
    raise SystemExit(main())
