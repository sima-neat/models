"""Benchmark one compiled BlazePose GHUM Heavy 3D MPK on a 720p COCO person frame and save its report.

See docs/getting-started.md for DevKit setup and commands.
"""

from __future__ import annotations

import model_report
import pyneat
from inference import BlazeposeGhumHeavy
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from model_report.performance import parse_performance_args
from utils.performance_helpers import load_inputs

ANNOTATIONS = "annotations/person_keypoints_val2017.json"
IMAGES = "val2017"
# Picks one image with a labelled person, so every run measures the same input.
FRAME_SEED = 0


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
            "the five raw outputs (no Neat decoder handles them). Not timed: CPU image decoding and 720p letterboxing, "
            "copying the outputs to NumPy, validating them, refining the landmarks with the heatmap and decoding."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    image, frame = load_inputs(args.dataset_dir, ANNOTATIONS, IMAGES, FRAME_SEED)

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
