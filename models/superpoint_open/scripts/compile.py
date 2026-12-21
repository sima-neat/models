#!/usr/bin/env python3
r"""Compile the converted SuperPoint Open ONNX, which convert.py cut at its raw heads, into one Modalix MPK, and check
the quantized keypoints against FP32.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the ONNX the conversion wrote (step 4). $calibration is the hpatches-cal archive that step
3 fetches, or a directory with at least 20 .ppm images under cal/<sequence>/.

    python models/superpoint_open/scripts/compile.py \
        --model build/superpoint_open/onnx/model.onnx \
        --build-profile w8a8 \
        --dataset "$calibration" \
        --output-dir build/superpoint_open/w8a8

w8a8 calibrates on 20 seeded images of the hpatches cal sequences. Every build stops before the MLA compile unless the
quantized model finds FP32's keypoints and describes them alike on seeded synthetic scenes, not drawn from the dataset.
It writes

    build/superpoint_open/w8a8/model/superpoint_open_w8a8_mpk.tar.gz

inference.py reads the model folder as the package, and the benchmarks take the MPK as --mpk. w16a16 and w8a16 read no
calibration images: leave out --dataset and use a fresh output directory.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import prepare_calibration_data
from keypoints import synthetic_image
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from quantize import quantization_config
from sima_utils.data.data_generator import DataGenerator
from surgery import INPUT, INPUT_SHAPE, OUTPUT_SHAPES
from utils.compile_helpers import audit_mpk, channels_first, keypoint_agreement

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "superpoint_open"
COMPONENT_ID = "model"
# The gate compares the quantized model's keypoints with FP32's on seeded synthetic scenes.
GATE_SEEDS = range(101, 105)
# The minimums catch a broken quantization and leave a margin below the lowest build, w8a16: recall 0.898,
# similarity 0.983. The DevKit accuracy stage judges smaller losses.
MIN_KEYPOINT_RECALL = 0.8
MIN_DESCRIPTOR_SIMILARITY = 0.9


def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> Path:
    """Quantize and compile the converted SuperPoint Open graph for one build profile, check its keypoints against
    FP32, and return its audited MPK."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)

    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"{profile_id} requires --dataset: a dataset-registry archive or an equivalent directory")

        sample_count = int(parameters["calibration_samples"])
        logging.info("Calibrating %s with %d sample(s)", profile_id, sample_count)
        images = prepare_calibration_data(dataset, sample_count)
        calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): images}))

    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True, exist_ok=False)

    with temporary_build_dir() as build_dir:
        importer = onnx_source(
            str(source), shape_dict={INPUT: tuple(INPUT_SHAPE)}, layout="NCHW", flexible_batch_size=True
        )
        loaded = load_model(importer, target=gen2_target)
        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=quantization_config(parameters),
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )

        check_quantized_keypoints(source, quantized)
        quantized.compile(output_path=str(build_dir / "mpk"), log_level=compiler_log_level())

        compiled = find_one_mpk(build_dir / "mpk")
        audit_mpk(compiled)

        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive


def check_quantized_keypoints(source: Path, quantized: Any) -> tuple[float, float]:
    """Require the quantized model to find FP32's keypoints and describe them alike on synthetic scenes."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    recalls, similarities = [], []

    for seed in GATE_SEEDS:
        image = synthetic_image(seed)
        expected = dict(zip(OUTPUT_SHAPES, session.run(None, {INPUT: image[None, None]})))
        outputs = quantized.execute({INPUT: image[None, :, :, None]}, fast_mode=False)

        recall, similarity = keypoint_agreement(expected, channels_first(list(outputs)))
        recalls.append(recall)
        similarities.append(similarity)

    recall = float(np.mean(recalls))
    similarity = float(np.mean(similarities))
    logging.info("Quantized keypoint recall %.3f, descriptor similarity %.3f", recall, similarity)

    if recall < MIN_KEYPOINT_RECALL or similarity < MIN_DESCRIPTOR_SIMILARITY:
        raise RuntimeError(
            f"quantized SuperPoint drifts from FP32: keypoint recall {recall:.3f} (minimum {MIN_KEYPOINT_RECALL}), "
            f"descriptor similarity {similarity:.3f} (minimum {MIN_DESCRIPTOR_SIMILARITY})"
        )

    return recall, similarity


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    # The compiler's imports already give the root logger a handler, which a plain basicConfig would keep.
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    (model,) = arguments.models

    archive = compile_model(model, arguments.output_dir, arguments.build_profile, arguments.dataset)
    print(f"Compiled MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
