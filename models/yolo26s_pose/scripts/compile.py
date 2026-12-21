#!/usr/bin/env python3
r"""Compile the converted YOLO26s-pose ONNX, which convert.py cut at its raw heads, into one Modalix MPK.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md). --model is the ONNX that step 4 writes. $calibration is the coco-2017-cal archive from step 3,
or a directory with person_keypoints_cal2017.json and at least 20 .jpg, .jpeg or .webp images in a cal2017/ folder that
it labels with a person's keypoints.

    python models/yolo26s_pose/scripts/compile.py \
        --model build/yolo26s_pose/onnx/model.onnx \
        --build-profile w8a8 \
        --dataset "$calibration" \
        --output-dir build/yolo26s_pose/w8a8

The w8a8 build calibrates on 20 seeded keypoint-labelled cal2017 images and saves its MPK as
build/yolo26s_pose/w8a8/model/yolo26s_pose_w8a8_mpk.tar.gz. inference.py takes that model/ folder as its model package,
and the benchmarks take the MPK as --mpk. w16a16 and w8a16 read no calibration images: leave out --dataset. Use a new
--output-dir for each build.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import prepare_calibration_data
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from quantize import quantization_config
from sima_utils.data.data_generator import DataGenerator
from surgery import INPUT, INPUT_SHAPE
from utils.compile_helpers import audit_mpk

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "yolo26s_pose"
COMPONENT_ID = "model"


def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> Path:
    """Quantize and compile the converted YOLO26s-pose graph for one build profile and return its audited MPK."""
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

        quantized.compile(output_path=str(build_dir / "mpk"), log_level=compiler_log_level())

        compiled = find_one_mpk(build_dir / "mpk")
        audit_mpk(compiled)
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    (model,) = arguments.models
    archive = compile_model(model, arguments.output_dir, arguments.build_profile, arguments.dataset)
    print(f"Compiled MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
