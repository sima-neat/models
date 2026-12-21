"""Provide performance.py with NetVLAD CLI parsing and seeded Pittsburgh 30k frame loading."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from model_inputs.frame import letterbox_to_720p, read_rgb


def parse_args(description: str, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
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


def load_inputs(dataset: Path, images_dir: str) -> tuple[Path, np.ndarray]:
    """Choose a reproducible Pittsburgh image and letterbox it into a 720p frame."""
    images = sorted((dataset / images_dir).rglob("*.jpg"))
    if not images:
        raise SystemExit(f"{dataset} has no images under {images_dir}/")

    image = random.Random(0).choice(images)
    frame = letterbox_to_720p(read_rgb(image))

    return image, frame
