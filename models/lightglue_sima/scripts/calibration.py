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
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

KEYPOINTS = 512
DESCRIPTOR_DIM = 256
IMAGE_WIDTH, IMAGE_HEIGHT = 640, 480
# LightGlue's learned keypoint projection (positional_encoder.projector.weight, [32, 2]) in the pinned checkpoint;
# surgery.py checks it against the checkpoint. Each row turns a normalized (x, y) into one phase.
KEYPOINT_PROJECTION = np.asarray(
    [
        (0.08307889848947525, 0.6770283579826355),
        (0.2924787104129791, -1.3345770835876465),
        (-0.17946763336658478, 0.37767863273620605),
        (-1.7804465293884277, 0.07290418446063995),
        (4.742271423339844, 0.04192909598350525),
        (-0.6150603294372559, -0.5539425015449524),
        (0.5707460641860962, -0.7389596700668335),
        (0.9712687134742737, 0.8281457424163818),
        (-0.20030216872692108, 0.2707810401916504),
        (1.2877042293548584, -1.461321234703064),
        (-0.2000124603509903, 2.509951591491699),
        (-1.294079303741455, -1.5296883583068848),
        (-0.018846875056624413, -0.263503760099411),
        (-0.5892465114593506, -3.978750228881836),
        (0.49129796028137207, -0.07836726307868958),
        (-2.107447862625122, -1.0425682067871094),
        (-0.7036137580871582, 1.3292676210403442),
        (0.2631824016571045, -0.06064942106604576),
        (0.08348358422517776, -0.45580562949180603),
        (-1.1755945682525635, -1.8248131275177002),
        (-0.24868594110012054, -0.008024108596146107),
        (-2.459657907485962, 3.6622157096862793),
        (-1.3779256343841553, 0.7491772770881653),
        (0.3156913220882416, -1.0809308290481567),
        (-1.581107258796692, -0.0007915684836916625),
        (0.5096097588539124, 2.4500083923339844),
        (-1.1046662330627441, 0.18838819861412048),
        (0.2666403651237488, -0.5631975531578064),
        (-0.6159634590148926, 0.0634341761469841),
        (-0.3680385649204254, 1.75062894821167),
        (0.5529704093933105, 1.0911672115325928),
        (0.4611802399158478, 0.6424494981765747),
    ],
    np.float32,
)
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


def prepare_calibration_data(dataset: Path, sample_count: int, seed: int) -> Iterable[dict]:
    """The first pairs of the seeded order as Model Compiler calibration data, one entry per matcher input.

    The inputs are channels-last, as the compiler takes them; the ONNX takes them channels-first. Calibration uses the
    numerical fidelity seed, so its pairs come before the span fidelity compares.
    """
    from afe.apis.defines import InputName
    from afe.core.utils import convert_data_generator_to_iterable
    from sima_utils.data.data_generator import DataGenerator

    samples = calibration_inputs(dataset, seed, sample_count)
    return convert_data_generator_to_iterable(DataGenerator({InputName(name): samples[name] for name in INPUT_SHAPES}))


def calibration_inputs(dataset: Path, seed: int, samples: int) -> dict[str, np.ndarray]:
    """The first pairs of the seeded order, each input stacked along the batch axis."""
    with opened(dataset) as root:
        pairs = seeded_pairs(root, seed)
        if len(pairs) < samples:
            raise ValueError(f"calibration requires {samples} pairs, the dataset has {len(pairs)}")
        stacked = [pair_inputs(root, pair) for pair in pairs[:samples]]
    return {name: np.concatenate([inputs[name] for inputs in stacked]) for name in INPUT_SHAPES}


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


def seeded_pairs(root: Path, seed: int) -> list[Pair]:
    """Every usable pair in one seeded order: calibration takes the first ones, numerical fidelity a later span."""
    pairs = sorted(usable_pairs(root), key=lambda pair: (pair.name0, pair.name1))
    random.Random(seed).shuffle(pairs)
    return pairs


def usable_pairs(root: Path) -> list[Pair]:
    """The pairs whose images both have the 512 keypoints the matcher takes, the last field of images.txt."""
    lines = (root / "annotations" / "images.txt").read_text(encoding="utf-8").splitlines()
    counts = {fields[0]: int(fields[-1]) for fields in map(str.split, lines)}
    return [pair for pair in read_pairs(root) if counts[pair.name0] == counts[pair.name1] == KEYPOINTS]


def read_pairs(root: Path) -> list[Pair]:
    """Every pair's image names, the first two fields of its pairs line."""
    return [Pair(*line.split()[:2]) for line in pairs_file(root).read_text(encoding="utf-8").splitlines()]


def pairs_file(root: Path) -> Path:
    return root / "annotations" / f"pairs_{split_of(root)}.txt"


def split_of(root: Path) -> str:
    """The variant's split, cal or val, which names its pairs file and its features directory."""
    splits = sorted(path.stem.removeprefix("pairs_") for path in (root / "annotations").glob("pairs_*.txt"))
    if len(splits) != 1:
        raise ValueError(f"expected one annotations/pairs_<split>.txt in {root}, found {splits}")
    return splits[0]


def pair_inputs(root: Path, pair: Pair) -> dict[str, np.ndarray]:
    return matcher_inputs(features(root, pair.name0), features(root, pair.name1))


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


def matcher_inputs(
    image0: tuple[np.ndarray, np.ndarray], image1: tuple[np.ndarray, np.ndarray]
) -> dict[str, np.ndarray]:
    """A pair's matcher inputs from each image's keypoints and descriptors."""
    return dict(zip(INPUT_SHAPES, (*image_inputs(*image0), *image_inputs(*image1))))


def image_inputs(keypoints: np.ndarray, descriptors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One image's matcher inputs [1, 1, 512, 128] and [1, 1, 512, 256] from its 512 keypoints and descriptors."""
    if keypoints.shape != (KEYPOINTS, 2) or descriptors.shape != (KEYPOINTS, DESCRIPTOR_DIM):
        raise ValueError(
            f"the matcher takes {KEYPOINTS} keypoints and descriptors per image, not {keypoints.shape} and "
            f"{descriptors.shape}"
        )
    return encoding(normalized(keypoints))[None, None], np.asarray(descriptors, np.float32)[None, None]


def normalized(keypoints: np.ndarray) -> np.ndarray:
    scale = max(IMAGE_WIDTH, IMAGE_HEIGHT) / 2
    return (keypoints - [IMAGE_WIDTH / 2, IMAGE_HEIGHT / 2]) / scale


def encoding(normalized_keypoints: np.ndarray) -> np.ndarray:
    """Normalized keypoints [..., 2] to their rotary encoding [..., 128]: the cosines, then the sines, of the projected
    phases, each repeated twice, as LightGlue's positional encoder computes them. The cosines and sines of the 32 phases
    are taken before the repeat, which halves the CPU's work."""
    phases = np.asarray(normalized_keypoints, np.float32) @ KEYPOINT_PROJECTION.T
    return np.repeat(np.concatenate([np.cos(phases), np.sin(phases)], -1), 2, -1)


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


def fidelity_inputs(dataset: Path, seed: int, offset: int, samples: int) -> list[dict[str, np.ndarray]]:
    """The declared span of the seeded order: each pair's matcher inputs."""
    with opened(dataset) as root:
        pairs = seeded_pairs(root, seed)
        if len(pairs) < offset + samples:
            raise ValueError(f"numerical fidelity needs {offset + samples} pairs, the dataset has {len(pairs)}")
        return [pair_inputs(root, pair) for pair in pairs[offset : offset + samples]]
