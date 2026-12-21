"""SuperGlue Outdoor's performance support: CLI parsing and reproducible feature-pair loading."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from calibration import dataset_root
from inference import Features, SuperglueOutdoor


def parse_args(argv: list[str] | None, description: str, dataset: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help=f"{dataset}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args(argv)

    dataset_id, _, directory = args.dataset.partition("=")
    if dataset_id != dataset or not directory:
        parser.error(f"--dataset must be {dataset}=<extracted directory>, got {args.dataset}")

    args.dataset_dir = Path(directory)

    return args


def _features(root: Path, name: str) -> Features:
    stem = root / "val" / Path(name).with_suffix("")

    return Features(
        np.load(stem / "keypoints.npy", allow_pickle=False),
        np.load(stem / "scores.npy", allow_pickle=False).astype(np.float32, copy=False),
        np.load(stem / "descriptors.npy", allow_pickle=False).astype(np.float32, copy=False),
        SuperglueOutdoor.IMAGE_SIZE,
    )


def load_inputs(dataset: Path, images_file: str, pairs_file: str) -> tuple[tuple[str, str], Features, Features]:
    """Pick a reproducible pair with 512 real keypoints in both images."""
    root = dataset_root(dataset)
    rows = (root / images_file).read_text(encoding="utf-8").splitlines()
    counts = {row.split()[0]: int(row.split()[4]) for row in rows}

    lines = (root / pairs_file).read_text(encoding="utf-8").splitlines()
    pairs = [tuple(line.split()[:2]) for line in lines if line.strip()]
    usable = [names for names in pairs if all(counts.get(name) == SuperglueOutdoor.KEYPOINTS for name in names)]
    if not usable:
        raise SystemExit(f"{pairs_file} lists no pair whose images both hold {SuperglueOutdoor.KEYPOINTS} keypoints")

    pair = random.Random(0).choice(usable)

    return pair, _features(root, pair[0]), _features(root, pair[1])
