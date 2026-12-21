"""Provide performance.py with CLI parsing and reproducible 720p NYU Depth V2 frame loading."""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/utils/performance_helpers.py

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from model_inputs.frame import letterbox_to_720p, read_rgb


def parse_args(argv: list[str] | None, description: str | None, dataset: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help=f"{dataset}=<extracted directory>")
    parser.add_argument("--output", required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if args.dataset_id != dataset:
        parser.error(f"--dataset must name {dataset}")

    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset_dir: Path, splits: tuple[str, ...]) -> tuple[Path, np.ndarray]:
    """Choose a reproducible official NYU test image and letterbox it into a 720p frame."""
    images = sorted(
        (path for split in splits for path in (dataset_dir / split).glob("rgb_*.jpg")),
        key=lambda path: int(path.stem.removeprefix("rgb_")),
    )
    if not images:
        raise SystemExit(f"{dataset_dir} has no NYU test images under {', '.join(splits)}")

    image = random.Random(0).choice(images)

    frame = letterbox_to_720p(read_rgb(image))

    return image, frame
