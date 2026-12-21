"""SuperGlue Outdoor's performance support: reproducible feature-pair loading."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from calibration import dataset_root
from inference import Features, SuperglueOutdoor


def _features(root: Path, name: str) -> Features:
    stem = root / "val" / Path(name).with_suffix("")

    return Features(
        np.load(stem / "keypoints.npy", allow_pickle=False),
        np.load(stem / "scores.npy", allow_pickle=False).astype(np.float32, copy=False),
        np.load(stem / "descriptors.npy", allow_pickle=False).astype(np.float32, copy=False),
        SuperglueOutdoor.IMAGE_SIZE,
    )


def load_inputs(dataset: Path, images_file: str, pairs_file: str) -> tuple[tuple[str, str], Features, Features]:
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
