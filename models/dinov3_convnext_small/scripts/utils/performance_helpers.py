"""Command-line parsing and seeded ImageNet 720p frame loading for DINOv3 ConvNeXt Small's performance.py."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from model_inputs.frame import letterbox_to_720p, read_rgb


def parse_args(argv: list[str] | None, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="imagenet-2012-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    # The benchmark runner passes the package's resources, here only the license. The benchmark reads none of them.
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if not args.dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset: Path, split: str) -> tuple[Path, np.ndarray]:
    """Choose a reproducible validation image and letterbox it into a 720p frame."""
    images = sorted((dataset / split).glob("*.JPEG"))
    if not images:
        raise SystemExit(f"{dataset} has no images under {split}/")

    path = random.Random(0).choice(images)
    frame = letterbox_to_720p(read_rgb(path))

    return path, frame
