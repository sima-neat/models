"""Provide performance.py with its command line and a synthetic stereo pair."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

DISPARITY = 16


def synthetic_pair(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Seeded noise as the left view, and the same noise 16 columns further left as the right view."""
    left = np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)
    return left, np.roll(left, -DISPARITY, axis=1)


def parse_args(description: str, argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The stage passes no --dataset, because model.yaml declares no accuracy dataset."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    return parser.parse_args(argv)
