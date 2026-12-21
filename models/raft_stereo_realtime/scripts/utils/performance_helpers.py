"""Provide performance.py with CLI parsing and reproducible 720p Scene Flow pair loading."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from model_inputs.frame import letterbox_to_720p, read_rgb


def parse_args(argv: list[str] | None, description: str | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="scene-flow-val=<extracted directory>")
    parser.add_argument("--output", required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if not args.dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset_dir: Path, test_list: str) -> tuple[str, np.ndarray, np.ndarray]:
    """Choose a reproducible test pair. Returns the left view's name and both views as 720p RGB frames."""
    lines = (dataset_dir / test_list).read_text(encoding="utf-8").splitlines()
    pairs = [line.split()[:2] for line in lines if line.strip()]
    if not pairs:
        raise SystemExit(f"{dataset_dir / test_list} lists no pairs")

    left, right = random.Random(0).choice(pairs)

    # Scene Flow views have the frame's aspect ratio, so they fill it and the views stay rectified.
    left_rgb, right_rgb = (letterbox_to_720p(read_rgb(dataset_dir / view)) for view in (left, right))

    return left, left_rgb, right_rgb
