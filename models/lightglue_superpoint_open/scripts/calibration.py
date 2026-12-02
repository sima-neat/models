"""LightGlue's inputs from the yfcc100m-keypoints dataset, for surgery.py, compile.py, performance.py and accuracy.py.

The dataset holds each image's SuperPoint keypoints, best first, in pixels of SuperPoint's 640x480 input, which is the
image stretched to that size, and their unit-length 256-d descriptors. The matcher takes exactly 512 real keypoints per
image and has no padding mask, so the scripts use only the pairs whose images both have 512: each archive holds one
image with fewer, which leaves out 22 of the 4,000 val pairs. The matcher takes each keypoint's rotary position
encoding, which the CPU computes in float32: the keypoint normalized as LightGlue normalizes it,
((x, y) - (320, 240)) / 320, times LightGlue's learned 2-to-32 projection, then the cosines and the sines, each repeated
twice. Float32 differs from float64 by at most 5e-7, far below the rounding of the BF16 and INT8 inputs. Computed in the
graph at BF16 instead, where the phases themselves round, the encoding kept 91% of the ONNX's matches at w16a16,
against 97% from the CPU.
"""

from __future__ import annotations

import random
import tarfile
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

KEYPOINTS = 512
DESCRIPTOR_DIM = 256
IMAGE_WIDTH, IMAGE_HEIGHT = 640, 480
# LightGlue's learned keypoint projection (positional_encoder.projector.weight, [32, 2]) in the pinned checkpoint;
# surgery.py checks it against the checkpoint. Each row turns a normalized (x, y) into one phase.
KEYPOINT_PROJECTION = np.asarray([
    (0.0854947566986084, 0.7020918130874634),
    (0.26871636509895325, -1.343772053718567),
    (-0.17508941888809204, 0.3897564709186554),
    (-1.771189570426941, 0.07710130512714386),
    (4.683239459991455, 0.032453227788209915),
    (-0.6384024024009705, -0.5625950694084167),
    (0.5581560730934143, -0.7535033822059631),
    (0.9596887230873108, 0.8204892873764038),
    (-0.21200059354305267, 0.2938738763332367),
    (1.2624377012252808, -1.4670966863632202),
    (-0.19674883782863617, 2.4657318592071533),
    (-1.278914213180542, -1.522815465927124),
    (-0.02551579661667347, -0.27914777398109436),
    (-0.5674156546592712, -3.9060261249542236),
    (0.5047741532325745, -0.08697035908699036),
    (-2.0867767333984375, -1.0273923873901367),
    (-0.6654467582702637, 1.3243860006332397),
    (0.26148661971092224, -0.06003360450267792),
    (0.07859617471694946, -0.460163414478302),
    (-1.167123794555664, -1.7916628122329712),
    (-0.25989818572998047, -0.020422648638486862),
    (-2.426820993423462, 3.644965410232544),
    (-1.3640786409378052, 0.7611141204833984),
    (0.29643216729164124, -1.085322618484497),
    (-1.5650378465652466, 0.009937570430338383),
    (0.48132115602493286, 2.4053618907928467),
    (-1.0955634117126465, 0.17944465577602386),
    (0.26439741253852844, -0.5847394466400146),
    (-0.6160565614700317, 0.0592828206717968),
    (-0.34302476048469543, 1.7316358089447021),
    (0.5419212579727173, 1.0914826393127441),
    (0.47214052081108093, 0.6409686803817749),
], np.float32)
# Cosines then sines of the 32 phases, each repeated twice: the rotary encoding of 64-wide attention heads.
ENCODING_DIM = 4 * len(KEYPOINT_PROJECTION)
# The matcher's inputs as the MPK and the compiler take them, channels-last: each image's 512 keypoints as the width of
# a one-row image. surgery.py's ONNX takes them channels-first.
INPUT_SHAPES = {
    "encoding0": (1, 1, KEYPOINTS, ENCODING_DIM),
    "descriptors0": (1, 1, KEYPOINTS, DESCRIPTOR_DIM),
    "encoding1": (1, 1, KEYPOINTS, ENCODING_DIM),
    "descriptors1": (1, 1, KEYPOINTS, DESCRIPTOR_DIM),
}
# LightGlue's filter_threshold: a mutual best pair matches when its assignment exceeds it.
MATCH_THRESHOLD = 0.1


@dataclass(frozen=True)
class Pair:
    name0: str
    name1: str


@contextmanager
def opened(path: Path) -> Iterator[Path]:
    """The dataset's root, holding annotations/, from an extracted directory or a Dataset Registry archive."""
    if path.is_dir():
        yield dataset_root(path)
        return
    with tempfile.TemporaryDirectory(prefix="yfcc100m-keypoints-") as directory:
        with tarfile.open(path, "r:*") as archive:
            # The data filter refuses absolute paths, links out of the directory and special files.
            archive.extractall(directory, filter="data")
        yield dataset_root(Path(directory))


def dataset_root(path: Path) -> Path:
    if (path / "annotations").is_dir():
        return path
    roots = [child for child in sorted(path.iterdir()) if (child / "annotations").is_dir()]
    if len(roots) != 1:
        raise ValueError(f"{path} holds no single yfcc100m-keypoints directory with annotations/")
    return roots[0]


def split_of(root: Path) -> str:
    """The variant's split, cal or val, which names its pairs file and its features directory."""
    splits = sorted(path.stem.removeprefix("pairs_") for path in (root / "annotations").glob("pairs_*.txt"))
    if len(splits) != 1:
        raise ValueError(f"expected one annotations/pairs_<split>.txt in {root}, found {splits}")
    return splits[0]


def pairs_file(root: Path) -> Path:
    return root / "annotations" / f"pairs_{split_of(root)}.txt"


def read_pairs(root: Path) -> list[Pair]:
    """Every pair's image names, the first two fields of its pairs line."""
    return [Pair(*line.split()[:2]) for line in pairs_file(root).read_text(encoding="utf-8").splitlines()]


def usable_pairs(root: Path) -> list[Pair]:
    """The pairs whose images both have the 512 keypoints the matcher takes, the last field of images.txt."""
    lines = (root / "annotations" / "images.txt").read_text(encoding="utf-8").splitlines()
    counts = {fields[0]: int(fields[-1]) for fields in map(str.split, lines)}
    return [pair for pair in read_pairs(root) if counts[pair.name0] == counts[pair.name1] == KEYPOINTS]


def seeded_pairs(root: Path, seed: int) -> list[Pair]:
    """Every usable pair in one seeded order: calibration takes the first ones, numerical fidelity a later span."""
    pairs = sorted(usable_pairs(root), key=lambda pair: (pair.name0, pair.name1))
    random.Random(seed).shuffle(pairs)
    return pairs


def features(root: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    """An image's 512 keypoints [512, 2] in pixels of the 640x480 input and its descriptors [512, 256]."""
    directory = root / split_of(root) / PurePosixPath(name).with_suffix("")
    keypoints = np.load(directory / "keypoints.npy").astype(np.float32)
    descriptors = np.load(directory / "descriptors.npy").astype(np.float32)
    if keypoints.ndim != 2 or keypoints.shape[1] != 2 or descriptors.shape != (len(keypoints), DESCRIPTOR_DIM):
        raise ValueError(f"{name}: unexpected keypoints {keypoints.shape} or descriptors {descriptors.shape}")
    if len(keypoints) != KEYPOINTS:
        raise ValueError(f"{name} has {len(keypoints)} keypoints; the matcher takes {KEYPOINTS} real keypoints")
    return keypoints, descriptors


def normalized(keypoints: np.ndarray) -> np.ndarray:
    scale = max(IMAGE_WIDTH, IMAGE_HEIGHT) / 2
    return (keypoints - [IMAGE_WIDTH / 2, IMAGE_HEIGHT / 2]) / scale


def encoding(normalized_keypoints: np.ndarray) -> np.ndarray:
    """Normalized keypoints [..., 2] to their rotary encoding [..., 128]: the cosines, then the sines, of the projected
    phases, each repeated twice, as LightGlue's positional encoder computes them. The cosines and sines of the 32 phases
    are taken before the repeat, which halves the CPU's work."""
    phases = np.asarray(normalized_keypoints, np.float32) @ KEYPOINT_PROJECTION.T
    return np.repeat(np.concatenate([np.cos(phases), np.sin(phases)], -1), 2, -1)


def image_inputs(keypoints: np.ndarray, descriptors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One image's matcher inputs [1, 1, 512, 128] and [1, 1, 512, 256] from its 512 keypoints and descriptors."""
    if keypoints.shape != (KEYPOINTS, 2) or descriptors.shape != (KEYPOINTS, DESCRIPTOR_DIM):
        raise ValueError(
            f"the matcher takes {KEYPOINTS} keypoints and descriptors per image, not {keypoints.shape} and "
            f"{descriptors.shape}"
        )
    return encoding(normalized(keypoints))[None, None], np.asarray(descriptors, np.float32)[None, None]


def matcher_inputs(
    image0: tuple[np.ndarray, np.ndarray], image1: tuple[np.ndarray, np.ndarray]
) -> dict[str, np.ndarray]:
    """A pair's matcher inputs from each image's keypoints and descriptors."""
    return dict(zip(INPUT_SHAPES, (*image_inputs(*image0), *image_inputs(*image1))))


def pair_inputs(root: Path, pair: Pair) -> dict[str, np.ndarray]:
    """A pair's matcher inputs."""
    return matcher_inputs(features(root, pair.name0), features(root, pair.name1))


def matches(assignment: np.ndarray, threshold: float = MATCH_THRESHOLD) -> np.ndarray:
    """LightGlue's match extraction: mutual best pairs whose assignment exceeds the threshold, as rows (i, j) of
    keypoint indices in image 0 and image 1."""
    assignment = np.asarray(assignment, np.float32).reshape(KEYPOINTS, KEYPOINTS)
    # Each column's best row, from the rows of a transposed copy: argmax(0) gives the same indices but strides down
    # the columns, which is slower on the board's CPU.
    best0, best1 = assignment.argmax(1), np.ascontiguousarray(assignment.T).argmax(1)
    rows = np.arange(len(best0))
    keep = (best1[best0] == rows) & (assignment[rows, best0] > threshold)
    return np.stack([rows[keep], best0[keep]], 1)


def calibration_inputs(dataset: Path, seed: int, samples: int) -> dict[str, np.ndarray]:
    """The first pairs of the seeded order, each input stacked along the batch axis."""
    with opened(dataset) as root:
        pairs = seeded_pairs(root, seed)
        if len(pairs) < samples:
            raise ValueError(f"calibration requires {samples} pairs, the dataset has {len(pairs)}")
        stacked = [pair_inputs(root, pair) for pair in pairs[:samples]]
    return {name: np.concatenate([inputs[name] for inputs in stacked]) for name in INPUT_SHAPES}


def fidelity_inputs(dataset: Path, seed: int, offset: int, samples: int) -> list[dict[str, np.ndarray]]:
    """The declared span of the seeded order: each pair's matcher inputs."""
    with opened(dataset) as root:
        pairs = seeded_pairs(root, seed)
        if len(pairs) < offset + samples:
            raise ValueError(f"numerical fidelity needs {offset + samples} pairs, the dataset has {len(pairs)}")
        return [pair_inputs(root, pair) for pair in pairs[offset : offset + samples]]
