"""Provide performance.py with SegFormer-B0's command-line parsing and seeded ADE20K frame loading."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from model_inputs.frame import letterbox_to_720p, read_rgb


def parse_args(argv: list[str] | None, description: str, dataset_id: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help=f"{dataset_id}=<extracted directory>")
    parser.add_argument("--output", required=True, help="directory for model-report.json")
    parser.add_argument("--resources", type=Path, help="package resource directory (license only)")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if not args.dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset_dir: Path, dataset_id: str, images_subdir: str) -> tuple[Path, np.ndarray]:
    root = dataset_dir / dataset_id if (dataset_dir / dataset_id).is_dir() else dataset_dir
    images = sorted((root / images_subdir).glob("*.jpg"))
    if not images:
        raise SystemExit(f"{root} has no images under {images_subdir}/")

    # A fixed seed keeps the measured frame identical across builds.
    image = random.Random(0).choice(images)
    frame = letterbox_to_720p(read_rgb(image))

    return image, frame
