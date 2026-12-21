"""Benchmark one compiled BlazePose GHUM Heavy 3D MPK on a 720p COCO person frame and save its report.

See docs/getting-started.md for DevKit setup and commands.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import BlazeposeGhumHeavy
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package
from model_report.performance import parse_performance_args

ANNOTATIONS = "annotations/person_keypoints_val2017.json"
IMAGES = "val2017"


def load_inputs(dataset: Path) -> tuple[Path, np.ndarray]:
    """One val2017 image with a labelled person, as accuracy scores, chosen with a fixed seed so every run measures
    the same input, letterboxed into a 720p RGB frame."""
    coco = json.loads((dataset / ANNOTATIONS).read_text(encoding="utf-8"))
    labelled = sorted({annotation["image_id"] for annotation in coco["annotations"] if annotation["num_keypoints"]})
    if not labelled:
        raise SystemExit(f"{dataset / ANNOTATIONS} labels no person keypoints")
    file_names = {record["id"]: record["file_name"] for record in coco["images"]}
    image = dataset / IMAGES / file_names[random.Random(0).choice(labelled)]
    return image, letterbox_to_720p(read_rgb(image))


def benchmark(model: BlazeposeGhumHeavy, inputs: list[pyneat.Tensor], image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = inputs

    return model_report.from_performance(
        model.model.benchmark(options),
        {"model": model.model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing stretched to the "
            f"{model.INPUT_SIZE}x{model.INPUT_SIZE} model input and pixels / 255 (the whole frame, not a person crop), "
            "raw landmark, pose logit and world landmark outputs (no Neat decoder handles them). Not timed: CPU image "
            "decoding and 720p letterboxing, copying the outputs to NumPy, validating and decoding them."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    image, frame = load_inputs(args.dataset_dir)

    with model_package("blazepose_ghum_heavy", {"model": args.mpk}) as model_package_dir:
        # Size Neat's input buffers for the benchmark frame.
        with BlazeposeGhumHeavy(model_package_dir, max_image_width=FRAME_WIDTH, max_image_height=FRAME_HEIGHT) as model:
            # The class's output checks stop the stage before timing if the runner fails.
            model.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(model, [model.image_tensor(frame)], f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
