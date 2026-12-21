#!/usr/bin/env python3
r"""Compile the converted NetVLAD ONNX into one Modalix MPK and measure its descriptor fidelity against it.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the ONNX the conversion wrote (step 4). $calibration is the pitts30k-cal archive that step
3 fetches, or a directory with at least 55 .jpg images under pitts30k/images/. It is both datasets: every build
calibrates on images 0 to 19 of a seeded shuffle, and fidelity compares images 50 to 54.

    python models/netvlad/scripts/compile.py \
        --model build/netvlad/onnx/model.onnx \
        --build-profile w8a8_mixed \
        --dataset "$calibration" \
        --fidelity-dataset "$calibration" \
        --output-dir build/netvlad/w8a8_mixed

w8a8_mixed stops unless the compiler ran the encoder's 12 convolutions before conv5_3 in INT8. It writes

    build/netvlad/w8a8_mixed/model/netvlad_w8a8_mixed_mpk.tar.gz
    build/netvlad/w8a8_mixed/fidelity.json

inference.py reads the model folder as the package, and the benchmarks take the MPK as --mpk.
"""

from __future__ import annotations

import logging
import shutil
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.configs import QuantizationPrecision
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import fidelity_samples, prepare_calibration_data
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from model_utils.fidelity import fidelity_report
from quantize import apply_mixed_precision, quantization_config
from sima_utils.data.data_generator import DataGenerator
from surgery import ENCODER_CONFIG
from utils.compile_helpers import (
    INPUT,
    INPUT_SHAPE,
    OUTPUT,
    annotated_precisions,
    audit_mpk,
    onnx_reference,
    write_fidelity_report,
)

# Importing afe installs a root handler at WARNING, so the recipe logs through its own INFO logger.
LOG = logging.getLogger("netvlad.compile")
LOG.setLevel(logging.INFO)
MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "netvlad"
COMPONENT_ID = "model"
ENCODER_CONVOLUTIONS = sum(item != "M" for item in ENCODER_CONFIG)


def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> tuple[Path, Any]:
    """Quantize and compile the converted graph for one build profile; return its audited MPK and quantized model."""
    if dataset is None:
        raise ValueError(
            "every build calibrates; pass the dataset-registry --dataset archive or an equivalent directory"
        )

    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    # Checks the profile's bf16_regions before it returns the source unmarked.
    source_graph = onnx.load(source)
    marked = apply_mixed_precision(source_graph, profile_id)

    # Calibration takes the first images of the fidelity seed's shuffle, before the images fidelity compares.
    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    sample_count = int(parameters["calibration_samples"])
    images = prepare_calibration_data(dataset, sample_count, selection)
    calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): images}))

    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True, exist_ok=False)

    with temporary_build_dir() as build_dir:
        graph = source
        if marked is not source_graph:
            # A mixed build profile compiles a marked copy, so the converted graph stays as published.
            graph = build_dir / "model.onnx"
            onnx.save(marked, graph)
            marks = Counter(annotated_precisions(marked))
            LOG.info("Marked %d encoder operations INT8 and conv5_3 BF16 (%d)", marks["int8"], marks["bfloat16"])

        importer = onnx_source(str(graph), shape_dict={INPUT: tuple(INPUT_SHAPE)}, layout="NCHW")
        loaded = load_model(importer, target=gen2_target)
        LOG.info("Quantizing %s with %d sample(s)", parameters["precision"], sample_count)
        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=quantization_config(parameters),
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
        if marked is not source_graph:
            require_mixed_precision(quantized)

        try:
            quantized.compile(output_path=str(build_dir / "mpk"), log_level=compiler_log_level())
        except SystemExit as exc:
            # AFE reports a compile error by raising SystemExit without a code, which would exit with status 0.
            raise RuntimeError("the Model Compiler failed to compile the model; its log above names the layer") from exc

        compiled = find_one_mpk(build_dir / "mpk")
        # Audit before copying, so a rejected MPK never leaves the temporary build.
        audit_mpk(compiled)

        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive, quantized


def require_mixed_precision(quantized: Any) -> None:
    """Fail unless AFE ran exactly the encoder's convolutions before conv5_3 in INT8, as the marks ask."""
    # The quantized model keeps its network private, and AFE renames every node, so count by operation.
    counts = Counter(
        type(node.ir.operation).__name__
        for node in quantized._net.iter_nodes_recursive()
        if getattr(node.ir, "quant_config", None) is not None
        and node.ir.quant_config.quantization_precision.value == QuantizationPrecision.INT_8
    )
    LOG.info("INT8 operations: %s", dict(sorted(counts.items())))
    if counts["ConvAddActivationOp"] != ENCODER_CONVOLUTIONS - 1:
        raise RuntimeError(
            f"expected the encoder's {ENCODER_CONVOLUTIONS - 1} convolutions before conv5_3 in INT8, "
            f"found {dict(counts)}"
        )


def measure_fidelity(
    reference: Callable[[np.ndarray], np.ndarray],
    candidate: Any,
    dataset: Path,
    config: dict[str, Any],
    profile_id: str,
) -> dict[str, Any]:
    """Compare the quantized graph's descriptors with the converted graph's on the declared images."""
    samples = fidelity_samples(dataset, config["selection"])
    compared = []

    for index, (name, sample) in enumerate(samples.items(), start=1):
        LOG.info("Fidelity image %d/%d: %s", index, len(samples), name)
        expected = reference(sample.transpose(2, 0, 1)[None])
        outputs = candidate.execute(inputs={InputName(INPUT): sample[None]}, use_jax=True)
        compared.append({OUTPUT: (expected, np.asarray(outputs[0]).reshape(expected.shape))})

    return fidelity_report(
        MODEL_ID,
        profile_id,
        config,
        compared,
        reference="Converted NetVLAD ONNX (ONNX Runtime)",
        candidate="Quantized AFE graph (JAX execute)",
    )


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    (model,) = arguments.models
    fidelity = load_metadata(MODEL_DIR)["numerical_fidelity"]

    archive, quantized = compile_model(model, arguments.output_dir, arguments.build_profile, arguments.dataset)
    print(f"Compiled MPK: {archive}", flush=True)

    report = measure_fidelity(
        onnx_reference(model), quantized, arguments.fidelity_dataset, fidelity, arguments.build_profile
    )
    write_fidelity_report(arguments.output_dir, report)
    LOG.info("Fidelity: %s", report["metrics"][0])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
