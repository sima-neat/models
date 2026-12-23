"""Select LAS2-M's Scene Flow calibration and fidelity pairs for compile.py."""

# Copied from models/lightstereo_s/scripts/calibration.py

from __future__ import annotations

import random
import tarfile
from pathlib import Path

import numpy as np
from scene_flow import WIDTH, Pair, model_disparity, preprocess_image, read_pfm

# The scene-flow cal archive holds scene_flow/cal.txt (left, right, disparity per line) and the listed files.
ROOT = "scene_flow"
CAL_LIST = "cal.txt"


def prepare_calibration_data(dataset: Path, sample_count: int, seed: int, width: int = WIDTH) -> np.ndarray:
    """Return the first sample_count pairs of the seeded order as one NHWC float32 batch of stacked frames.

    The ONNX input is NCHW. The Model Compiler takes calibration data channels-last.
    """
    frames, _ = read_pairs(dataset, selected_pairs(dataset, seed, 0, sample_count), width)

    return frames


def selected_pairs(dataset: Path, seed: int, offset: int, samples: int) -> list[Pair]:
    """Return a span of the cal.txt pairs in one seeded order: calibration takes the first, fidelity a later span."""
    pairs = _lines(dataset)
    if offset + samples > len(pairs):
        raise ValueError(f"the selection needs {offset + samples} pairs, but {dataset} has {len(pairs)}")
    random.Random(seed).shuffle(pairs)
    return pairs[offset : offset + samples]


def _lines(dataset: Path) -> list[Pair]:
    """The (left, right, disparity) paths cal.txt lists, in list order."""
    with tarfile.open(dataset, "r:gz") as archive:
        stream = archive.extractfile(f"{ROOT}/{CAL_LIST}")
        if stream is None:
            raise ValueError(f"{dataset} has no {ROOT}/{CAL_LIST}")
        lines = [tuple(line.split()) for line in stream.read().decode().splitlines() if line.strip()]
    if not lines or any(len(line) != 3 for line in lines):
        raise ValueError(f"{dataset} must list a left image, a right image and a disparity per line of {CAL_LIST}")
    return lines


def read_pairs(dataset: Path, pairs: list[Pair], width: int = WIDTH) -> tuple[np.ndarray, np.ndarray]:
    """Return the pairs as one NHWC batch of stacked frames, left view above right, and their left views' true
    disparities on the grid of a build that takes views of this width, in order."""
    wanted = {path for pair in pairs for path in pair}
    found: dict[str, bytes] = {}
    with tarfile.open(dataset, "r|gz") as archive:
        for member in archive:
            name = member.name.removeprefix(f"{ROOT}/")
            if name in wanted and member.isfile():
                found[name] = archive.extractfile(member).read()
    missing = sorted(wanted - set(found))
    if missing:
        raise ValueError(f"{dataset} lacks {len(missing)} listed files, e.g. {missing[:2]}")
    frames = np.stack(
        [
            np.concatenate([preprocess_image(found[view], width) for view in (left, right)], axis=0)
            for left, right, _ in pairs
        ]
    )
    return frames, np.stack([model_disparity(read_pfm(found[disparity]), width) for _, _, disparity in pairs])
