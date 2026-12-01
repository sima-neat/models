#!/usr/bin/env python3
"""Cut the converted FCN-HRNet-W18 ONNX, compile it into one Modalix MPK and measure its numerical fidelity."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from afe.apis.defines import (
    BiasCorrectionType,
    HistogramMSEMethod,
    InputName,
    QuantizationParams,
    SkipCalibration,
    bfloat16_scheme,
    gen2_target,
    quantization_scheme,
)
from afe.apis.loaded_net import load_model
from afe.apis.model import L2CachingMode
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import IMAGE_SIZE, calibration_samples, fidelity_names, preprocess_image
from model_inputs.images import read_images
from model_registry.compile_script import compiler_log_level, component_parameters, parse_arguments, read_mpk_manifest
from model_registry.model import load_model as load_metadata
from sima_utils.data.data_generator import DataGenerator
from surgery import prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "fcn_hrnet_w18"
COMPONENT_ID = "model"
INPUT = "image"
INPUT_SHAPE = (1, 3, IMAGE_SIZE, IMAGE_SIZE)
CLASS_COUNT = 150
LOGITS_SHAPE = (1, CLASS_COUNT, IMAGE_SIZE // 4, IMAGE_SIZE // 4)
# MPK manifests record each public tensor's size in bytes; the MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INPUT_SHAPE) * 4}
OUTPUT_BYTES = [math.prod(LOGITS_SHAPE) * 4]


def _quantization(precision: str, calibration_bins: int | None) -> QuantizationParams:
    """Only INT8 activations need calibration; BF16 uses the SDK's skip-calibration path."""
    if precision == "w8a8":
        return QuantizationParams(
            calibration_method=HistogramMSEMethod(calibration_bins),
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            biascorr_type=BiasCorrectionType.REGULAR,
        )
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    raise ValueError(f"unsupported precision: {precision}")


def audit_mpk(archive: Path) -> None:
    """Require the whole network on one MLA segment, with no host code, and the declared interface."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = sorted(manifest.get("plugins", []), key=lambda item: item.get("sequence", 0))
    mla_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() == "MLA"]
    host_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() in {"A65", "APU"}]
    if len(elfs) != 1 or len(mla_plugins) != 1 or shared_objects or host_plugins:
        raise RuntimeError(
            f"invalid MPK: MLA={len(mla_plugins)}, ELF={len(elfs)}, host={len(host_plugins)}, "
            f"shared_objects={shared_objects}"
        )
    inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    if inputs != INPUT_BYTES:
        raise RuntimeError(f"MPK input interface mismatch: {inputs}")
    outputs = [node.get("size") for node in (plugins[-1] if plugins else {}).get("output_nodes", [])]
    if outputs != OUTPUT_BYTES:
        raise RuntimeError(f"MPK output interface mismatch: {outputs}")


def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> tuple[Path, Any]:
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    precision = str(parameters["precision"])
    calibration_bins = int(parameters["calibration_bins"]) if precision == "w8a8" else None
    quantization = _quantization(precision, calibration_bins)
    calibration_data = None
    if precision == "w8a8":
        if dataset is None:
            raise ValueError("the INT8 build requires --dataset from dataset-registry")
        samples = calibration_samples(dataset, int(parameters["calibration_samples"]))
        calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): samples}))
    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True, exist_ok=False)

    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        build_dir = Path(temporary)
        graph = prepare_model(source, build_dir / "graph")
        importer = onnx_source(str(graph), shape_dict={INPUT: INPUT_SHAPE}, layout="NCHW")
        loaded = load_model(importer, target=gen2_target)
        logging.info("Quantizing %s", precision)
        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=quantization,
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
        quantized.compile(
            output_path=str(build_dir),
            batch_size=1,
            compress=True,
            log_level=compiler_log_level(),
            tessellate_parameters=None,
            l2_caching_mode=L2CachingMode.NONE,
            deployable=True,
        )
        archives = sorted(build_dir.glob("*_mpk.tar.gz"))
        if len(archives) != 1:
            raise RuntimeError(f"expected one MPK, found {len(archives)}")
        audit_mpk(archives[0])
        archive = component_dir / archives[0].name
        shutil.copyfile(archives[0], archive)
    return archive, quantized


def _logits(outputs: Any) -> np.ndarray:
    """The quantized graph's logits in the ONNX NCHW order; the SDK returns them channels-last."""
    logits = np.asarray(outputs[0], dtype=np.float64)
    if logits.shape == (1, *LOGITS_SHAPE[2:], CLASS_COUNT):
        logits = logits.transpose(0, 3, 1, 2)
    if logits.shape != LOGITS_SHAPE:
        raise RuntimeError(f"unexpected logits shape {logits.shape}")
    return logits


def measure_fidelity(source: Path, candidate: Any, dataset: Path, config: dict[str, Any], profile_id: str) -> dict:
    """Compare the quantized graph's logits and per-pixel classes with the ONNX source on ADE20K training images.

    The reference is the source as surgery.py cuts it, ending at the same decode-head logits as the compiled graph.
    """
    selection = config["selection"]
    names = fidelity_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    images = read_images(dataset, names)
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-fidelity-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        graph = prepare_model(source, Path(temporary))
        reference = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    totals = {"count": 0, "dot": 0.0, "expected": 0.0, "actual": 0.0, "error": 0.0, "absolute": 0.0, "max": 0.0}
    agreeing = pixels = 0
    for name in names:
        sample = preprocess_image(images[name])
        expected = reference.run(None, {INPUT: sample.transpose(2, 0, 1)[None]})[0].astype(np.float64)
        actual = _logits(candidate.execute(inputs={InputName(INPUT): sample[None]}, use_jax=True))
        if not (np.isfinite(expected).all() and np.isfinite(actual).all()):
            raise RuntimeError(f"logits for {name} contain non-finite values")
        error = actual - expected
        totals["count"] += expected.size
        totals["dot"] += float(np.dot(expected.ravel(), actual.ravel()))
        totals["expected"] += float(np.sum(expected**2))
        totals["actual"] += float(np.sum(actual**2))
        totals["error"] += float(np.sum(error**2))
        totals["absolute"] += float(np.sum(np.abs(error)))
        totals["max"] = max(totals["max"], float(np.max(np.abs(error))))
        agreeing += int(np.sum(actual.argmax(1) == expected.argmax(1)))
        pixels += expected.shape[2] * expected.shape[3]
    # The fidelity schema holds only the numerical metrics, so the class agreement goes to the log.
    logging.info("Per-pixel class agreement with the ONNX source: %.4f over %d images", agreeing / pixels, len(names))
    count = totals["count"]
    expected_rms = max(np.sqrt(totals["expected"] / count), np.finfo(np.float64).eps)
    norm = np.sqrt(totals["expected"] * totals["actual"])
    return {
        "schema_version": 1,
        "model_id": MODEL_ID,
        "build_profile_id": profile_id,
        "status": config["status"],
        "reference": "ONNX source cut by surgery.py (ONNX Runtime)",
        "candidate": "Quantized AFE graph (JAX execute)",
        "dataset": {key: config["dataset"][key] for key in ("id", "variant", "sha256")},
        "selection": selection,
        "samples": len(names),
        "metrics": [
            {
                "name": "logits",
                "cosine_similarity": float(np.clip(totals["dot"] / norm if norm else 1.0, -1.0, 1.0)),
                "normalized_rmse": float(np.sqrt(totals["error"] / count) / expected_rms),
                "mean_absolute_error": float(totals["absolute"] / count),
                "max_absolute_error": totals["max"],
            }
        ],
    }


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    # force replaces any handler an import installed first, which would otherwise drop these lines from the job log.
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    archive, quantized = compile_model(arguments.model, arguments.output_dir, arguments.build_profile, arguments.dataset)
    logging.info("Compiled MPK: %s", archive)
    fidelity = load_metadata(MODEL_DIR).get("numerical_fidelity")
    if fidelity is not None:
        logging.info("Measuring numerical fidelity on %d images", fidelity["selection"]["samples"])
        report = measure_fidelity(
            arguments.model, quantized, arguments.fidelity_dataset, fidelity, arguments.build_profile
        )
        (arguments.output_dir / "fidelity.json").write_text(
            json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        logging.info("Fidelity: %s", report["metrics"][0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
