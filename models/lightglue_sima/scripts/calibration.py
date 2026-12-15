"""LightGlue's inputs from yfcc100m-superpoint-open, for surgery.py, compile.py, performance.py and accuracy.py.

The dataset holds each image's SuperPoint Open keypoints, best first, in pixels of SuperPoint's 640x480 input, which is
the image stretched to that size, and their unit-length 256-d descriptors. The matcher takes exactly 512 real keypoints
per image and has no padding mask, so the scripts use only the pairs whose images both have 512, which every image of
yfcc100m-superpoint-open has. The matcher takes each keypoint's rotary position encoding, which the CPU computes in
float32: the keypoint normalized as LightGlue normalizes it, ((x, y) - (320, 240)) / 320, times LightGlue's learned
2-to-32 projection, then the cosines and the sines, each repeated twice. Float32 differs from float64 by at most 5e-7,
far below the rounding of the BF16 and INT8 inputs. In lightglue_superpoint, with the same recipe, the encoding computed
in the graph at BF16 instead, where the phases themselves round, kept 91% of the ONNX's matches at w16a16, against 97%
from the CPU.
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
    (0.08318950235843658, 0.6774044632911682),
    (0.2920153737068176, -1.3349378108978271),
    (-0.17980918288230896, 0.3783778250217438),
    (-1.7823086977005005, 0.07210353016853333),
    (4.744513988494873, 0.04180072993040085),
    (-0.6157473921775818, -0.5543196201324463),
    (0.5716578364372253, -0.7401420474052429),
    (0.9733695387840271, 0.8295098543167114),
    (-0.2004658728837967, 0.27083060145378113),
    (1.287962794303894, -1.4621189832687378),
    (-0.19961653649806976, 2.511103630065918),
    (-1.2951748371124268, -1.531430959701538),
    (-0.019307244569063187, -0.262973815202713),
    (-0.5902109146118164, -3.9794089794158936),
    (0.4916444718837738, -0.07793774455785751),
    (-2.10978627204895, -1.044113278388977),
    (-0.7042346000671387, 1.3306858539581299),
    (0.2637191712856293, -0.06063549965620041),
    (0.08325491845607758, -0.4559934139251709),
    (-1.1780943870544434, -1.8275517225265503),
    (-0.24958890676498413, -0.008069454692304134),
    (-2.4558589458465576, 3.657297372817993),
    (-1.3794723749160767, 0.7489506602287292),
    (0.3159292936325073, -1.082567572593689),
    (-1.5829063653945923, -0.0016104200622066855),
    (0.510277271270752, 2.450988292694092),
    (-1.1056272983551025, 0.18773646652698517),
    (0.26688459515571594, -0.5642189383506775),
    (-0.6180219054222107, 0.06329232454299927),
    (-0.3679959177970886, 1.752336859703064),
    (0.5551366806030273, 1.0927859544754028),
    (0.462662011384964, 0.6437541842460632),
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
    with tempfile.TemporaryDirectory(prefix="yfcc100m-superpoint-open-") as directory:
        with tarfile.open(path, "r:*") as archive:
            # The data filter refuses absolute paths, links out of the directory and special files.
            archive.extractall(directory, filter="data")
        yield dataset_root(Path(directory))


def dataset_root(path: Path) -> Path:
    if (path / "annotations").is_dir():
        return path
    roots = [child for child in sorted(path.iterdir()) if (child / "annotations").is_dir()]
    if len(roots) != 1:
        raise ValueError(f"{path} holds no single yfcc100m-superpoint-open directory with annotations/")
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
