r"""Benchmark one compiled NetVLAD MPK with Neat Core on a Pittsburgh 30k image and save its report.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/netvlad.

    ~/pyneat/bin/python models/netvlad/scripts/performance.py \
        --mpk build/netvlad/w8a8_mixed/model/netvlad_w8a8_mixed_mpk.tar.gz \
        --dataset pitts30k-val=/media/nvme/datasets/pitts30k-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it. For another build
profile, replace w8a8_mixed in the paths.
"""

# Copied from models/yolo26n/scripts/performance.py

from __future__ import annotations

import argparse
import random
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import Netvlad
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package

# pitts30k-val keeps every database and query JPEG under images/.
IMAGES = "images"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="pitts30k-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if not args.dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset: Path) -> tuple[Path, np.ndarray]:
    """Choose a reproducible Pittsburgh image and letterbox it into a 720p frame."""
    images = sorted((dataset / IMAGES).rglob("*.jpg"))
    if not images:
        raise SystemExit(f"{dataset} has no images under {IMAGES}/")

    image = random.Random(0).choice(images)
    frame = letterbox_to_720p(read_rgb(image))

    return image, frame


def benchmark(extractor: Netvlad, frame: np.ndarray, image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [extractor.frame_tensor(frame)]

    workload = (
        f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, "
        "Neat preprocessing stretched to the model input. "
        "Not timed: CPU image decoding, 720p letterboxing, copying the descriptor to NumPy and validating it."
    )

    return model_report.from_performance(
        extractor.model.benchmark(options),
        {"model": extractor.model},
        workload=workload,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    image, frame = load_inputs(args.dataset_dir)

    with model_package("netvlad", {"model": args.mpk}) as model_package_dir:
        with Netvlad(model_package_dir) as extractor:
            # The class's output checks stop the stage before timing if the runner fails.
            extractor.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(extractor, frame, f"{args.dataset_id} {image.parent.name}/{image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
