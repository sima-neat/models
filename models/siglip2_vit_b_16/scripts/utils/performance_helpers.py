"""Provide performance.py with SigLIP 2 ViT-B/16 CLI parsing and seeded benchmark frame loading."""

from __future__ import annotations

import argparse
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from model_inputs.frame import letterbox_to_720p, read_rgb


def parse_args(description: str, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=<path>, for each component")
    parser.add_argument("--dataset", required=True, help="imagenet-2012-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument(
        "--resources", type=Path, help="package root; text_encoder/tokenizer.json defaults to the MPK location"
    )
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be imagenet-2012-val=<extracted directory>")

    dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_id = dataset_id
    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str], components: Sequence[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(values) != len(components) or set(mpks) != set(components) or not all(mpks.values()):
        raise SystemExit(f"--mpk must name exactly {' and '.join(f'{name}=<path>' for name in components)}")

    return {name: Path(path) for name, path in mpks.items()}


def load_inputs(dataset: Path, split: str) -> tuple[Path, np.ndarray]:
    """Choose a reproducible validation image and letterbox it into a 720p frame."""
    images = sorted((dataset / split).glob("*.JPEG"))
    if not images:
        raise SystemExit(f"{dataset} has no images under {split}/")

    path = random.Random(0).choice(images)
    frame = letterbox_to_720p(read_rgb(path))

    return path, frame
