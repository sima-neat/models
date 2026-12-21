"""Provide performance.py with YOLO26x-seg CLI parsing and seeded COCO 720p frame loading."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from model_inputs.frame import letterbox_to_720p, read_rgb


def parse_args(argv: list[str] | None, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset: Path, images_subdir: str) -> tuple[Path, np.ndarray]:
    """Choose a reproducible validation image and letterbox it into a 720p frame."""
    images = sorted((dataset / images_subdir).glob("*.jpg"))
    if not images:
        raise SystemExit(f"{dataset} has no images under {images_subdir}/")

    image = random.Random(0).choice(images)
    frame = letterbox_to_720p(read_rgb(image))

    return image, frame
