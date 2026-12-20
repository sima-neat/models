"""Select LightStereo-L's Scene Flow calibration and fidelity pairs and read them as its side-by-side input.

compile.py imports this module: calibration takes the first pairs of one seeded order of the scene-flow cal pairs,
and the fidelity comparison a later span of the same order, so no pair does both. AFE is imported only inside
prepare_calibration_data, so the module loads on a host without the Model Compiler.
"""

from __future__ import annotations

import random
import tarfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from scene_flow import Pair, preprocess_image, read_pfm

# The scene-flow cal archive holds scene_flow/cal.txt (left, right, disparity per line) and the listed files.
ROOT = "scene_flow"
CAL_LIST = "cal.txt"


def prepare_calibration_data(dataset: Path, sample_count: int, seed: int, input_name: str) -> Iterable[dict]:
    """Return the first sample_count pairs of the seeded order as AFE calibration data for the named input."""
    from afe.apis.defines import InputName
    from afe.core.utils import convert_data_generator_to_iterable
    from sima_utils.data.data_generator import DataGenerator

    frames, _ = read_pairs(dataset, selected_pairs(dataset, seed, 0, sample_count))

    return convert_data_generator_to_iterable(DataGenerator({InputName(input_name): frames}))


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


def read_pairs(dataset: Path, pairs: list[Pair]) -> tuple[np.ndarray, np.ndarray]:
    """Return the pairs as one NHWC batch of side-by-side frames, [left | right] views preprocessed, and their left
    views' true disparities, in order."""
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
            np.concatenate([preprocess_image(found[left]), preprocess_image(found[right])], axis=1)
            for left, right, _ in pairs
        ]
    )
    return frames, np.stack([read_pfm(found[disparity]) for _, _, disparity in pairs])
