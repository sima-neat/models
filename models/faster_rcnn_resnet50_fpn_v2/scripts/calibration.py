"""Select calibration images, and prepare the backbone's inputs and the box head's pooled regions for compile.py.

The box head's input exists only between the detector's CPU steps, so this module also holds those steps in NumPy.
baseline_accuracy.py scores the converted graphs with them, and the tests compare inference.py's C kernel with them.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from model_inputs.images import image_names, read_images
from surgery import (
    ANCHORS,
    CHANNELS,
    DELTA_GAIN,
    GRID_COLUMNS,
    GRID_ROWS,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    LEVEL_SIZES,
    OBJECTNESS_GAIN,
    PITCH,
    POOL,
    REGIONS,
    STRIDES,
)

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".webp")
# A COCO root can hold val2017/ beside cal2017/. Calibration draws only from cal2017/, so no scored image calibrates.
CALIBRATION_SPLIT = "cal2017"
SEED = 42
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
# Neat's default letterbox fill.
FILL = 114

# Torchvision's fasterrcnn_resnet50_fpn_v2 inference settings.
ANCHOR_SIZES = (32, 64, 128, 256, 512)
ASPECT_RATIOS = (0.5, 1.0, 2.0)
LEVEL_TOP = 1000
RPN_NMS_THRESHOLD = 0.7
RPN_MIN_SIZE = 1e-3
SIZE_LIMIT = np.float32(np.log(1000 / 16))
SAMPLES = 2


def prepare_calibration_data(dataset: Path, count: int) -> np.ndarray:
    """Return the backbone's calibration images as one float32 NHWC batch."""
    return np.stack([image for image, _ in calibration_images(dataset, count)])


def region_grids(dataset: Path, count: int, backbone: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Return one tiled NHWC box head input per calibration image, pooled from the backbone's (1, 271, 1, R) output."""
    grids = []
    for image, picture in calibration_images(dataset, count):
        features, objectness, deltas = split_cells(backbone(image.transpose(2, 0, 1)[None]))
        boxes = propose(objectness, deltas, picture)
        grids.append(tile_regions(roi_align(features, boxes)))

    return np.stack(grids)


def calibration_images(dataset: Path, count: int) -> Iterator[tuple[np.ndarray, tuple[float, float]]]:
    """Yield the seeded sample's images as preprocess_image() returns them."""
    names = [
        name for name in image_names(dataset, IMAGE_SUFFIXES) if CALIBRATION_SPLIT in PurePosixPath(name).parent.parts
    ]
    if not 1 <= count <= len(names):
        raise ValueError(f"cannot select {count} calibration images from {len(names)} in {CALIBRATION_SPLIT}/")

    selected = random.Random(SEED).sample(names, count)
    contents = read_images(dataset, selected)
    for name in selected:
        bgr = cv2.imdecode(np.frombuffer(contents[name], np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise ValueError(f"could not decode {name}")
        yield preprocess_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def preprocess_image(image: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """Letterbox and normalize RGB pixels as Neat does, with the picture in the top-left corner.

    Returns the (height, width, 3) float32 input and the picture's (width, height) in it.
    """
    height, width = image.shape[:2]
    scale = min(INPUT_WIDTH / width, INPUT_HEIGHT / height)
    # One side fills the input. Neat rounds the other to the nearest pixel, and a half up, for a top-left letterbox.
    # For a centered one it rounds up.
    if INPUT_WIDTH * height < INPUT_HEIGHT * width:
        resized = (INPUT_WIDTH, int(height * scale + 0.5))
    else:
        resized = (int(width * scale + 0.5), INPUT_HEIGHT)

    canvas = np.full((INPUT_HEIGHT, INPUT_WIDTH, 3), FILL, np.uint8)
    canvas[: resized[1], : resized[0]] = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)

    return (canvas.astype(np.float32) / 255 - MEAN) / STD, (width * scale, height * scale)


def split_cells(cells: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Split the backbone's (1, 271, 1, R) output into (H, W, 256) features, and objectness and deltas per anchor."""
    rows = cells[0, :, 0].T
    levels = np.split(rows, np.cumsum([height * width for height, width in LEVEL_SIZES])[:-1])

    features = [
        level[:, :CHANNELS].reshape(*size, CHANNELS) for level, size in zip(levels[:4], LEVEL_SIZES[:4], strict=True)
    ]
    objectness = [level[:, CHANNELS : CHANNELS + ANCHORS].reshape(-1) * OBJECTNESS_GAIN for level in levels]
    deltas = [level[:, CHANNELS + ANCHORS :].reshape(-1, 4) * DELTA_GAIN for level in levels]

    return features, objectness, deltas


def propose(objectness: list[np.ndarray], deltas: list[np.ndarray], picture: tuple[float, float]) -> np.ndarray:
    """Return up to REGIONS (x1, y1, x2, y2) boxes, best first: each level's top anchors, decoded, after NMS."""
    boxes, scores = [], []
    for level, (logits, offsets) in enumerate(zip(objectness, deltas, strict=True)):
        top = np.argsort(-logits, kind="stable")[:LEVEL_TOP]
        decoded = decode_boxes(offsets[top], anchors(level)[top], picture)
        score = 1 / (1 + np.exp(-logits[top]))

        large = (decoded[:, 2:] - decoded[:, :2] >= RPN_MIN_SIZE).all(axis=1)
        decoded, score = decoded[large], score[large]
        kept = nms(decoded, RPN_NMS_THRESHOLD)
        boxes.append(decoded[kept])
        scores.append(score[kept])

    order = np.argsort(-np.concatenate(scores), kind="stable")[:REGIONS]

    return np.concatenate(boxes)[order]


def anchors(level: int) -> np.ndarray:
    """Return a level's (H * W * 3, 4) anchors, with torchvision's rounding of both the sizes and the strides."""
    rows, columns = LEVEL_SIZES[level]
    roots = np.sqrt(np.array(ASPECT_RATIOS, np.float32))
    half = np.round(np.stack([ANCHOR_SIZES[level] / roots, ANCHOR_SIZES[level] * roots], axis=1) / 2)

    y, x = np.meshgrid(
        np.arange(rows) * (INPUT_HEIGHT // rows), np.arange(columns) * (INPUT_WIDTH // columns), indexing="ij"
    )
    centers = np.stack([x, y], axis=2).reshape(-1, 1, 2)

    return np.concatenate([centers - half, centers + half], axis=2).reshape(-1, 4).astype(np.float32)


def decode_boxes(deltas: np.ndarray, boxes: np.ndarray, picture: tuple[float, float]) -> np.ndarray:
    """Move and scale (N, 4) boxes by their deltas, and clip them to the picture."""
    size = boxes[:, 2:] - boxes[:, :2]
    center = boxes[:, :2] + size / 2 + deltas[:, :2] * size
    half = size * np.exp(np.minimum(deltas[:, 2:], SIZE_LIMIT)) / 2

    return np.concatenate([center - half, center + half], axis=1).clip(0, [*picture, *picture]).astype(np.float32)


def nms(boxes: np.ndarray, threshold: float) -> np.ndarray:
    """Return the indices greedy NMS keeps of boxes sorted by decreasing score."""
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    alive = np.ones(len(boxes), bool)
    for index, box in enumerate(boxes):
        if alive[index]:
            later = slice(index + 1, None)
            sides = np.minimum(box[2:], boxes[later, 2:]) - np.maximum(box[:2], boxes[later, :2])
            shared = np.maximum(sides, 0).prod(axis=1)
            alive[later] &= shared <= threshold * (areas[index] + areas[later] - shared)

    return np.flatnonzero(alive)


def roi_align(features: list[np.ndarray], boxes: np.ndarray) -> np.ndarray:
    """Pool each box from the FPN level that fits its size into (N, 7, 7, 256), as torchvision's MultiScaleRoIAlign."""
    size = np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    levels = np.clip(np.floor(4 + np.log2(size / 224 + np.float32(1e-6))), 2, 5).astype(int) - 2

    pooled = np.empty((len(boxes), POOL, POOL, CHANNELS), np.float32)
    for index, (box, level) in enumerate(zip(boxes, levels, strict=True)):
        x1, y1, x2, y2 = box / STRIDES[level]
        feature = features[level]
        rows, row_weights = axis_samples(y1, y2, feature.shape[0])
        columns, column_weights = axis_samples(x1, x2, feature.shape[1])
        taps = feature[rows[:, None], columns]
        # Two plain sums. einsum's optimize=True calls a threaded BLAS, over 100 times slower on arrays this small.
        pooled_rows = np.einsum("pi,ijc->pjc", row_weights, taps)
        pooled[index] = np.einsum("qj,pjc->pqc", column_weights, pooled_rows)

    return pooled


def axis_samples(start: float, end: float, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the map cells that a box's samples read along one axis, and each bin's (7, cells) weights on them.

    A sample more than one cell outside the map counts as zero, and one closer reads the edge.
    """
    bin_size = max(end - start, 1.0) / POOL
    positions = start + (np.arange(POOL * SAMPLES) + 0.5) / SAMPLES * bin_size
    inside = (positions >= -1) & (positions <= size)
    positions = positions.clip(0, size - 1)
    low = positions.astype(int)
    fraction = positions - low

    weights = np.zeros((POOL, 2, POOL * SAMPLES), np.float32)
    bins, samples = np.arange(POOL * SAMPLES) // SAMPLES, np.arange(POOL * SAMPLES)
    weights[bins, 0, samples] = inside * (1 - fraction) / SAMPLES
    weights[bins, 1, samples] = inside * fraction / SAMPLES

    return np.concatenate([low, np.minimum(low + 1, size - 1)]), weights.reshape(POOL, -1)


def tile_regions(pooled: np.ndarray) -> np.ndarray:
    """Lay up to REGIONS pooled maps out as the box head's (height, width, 256) input, with zeros elsewhere."""
    cells = np.zeros((REGIONS, PITCH, PITCH, CHANNELS), np.float32)
    cells[: len(pooled), :POOL, :POOL] = pooled
    grid = cells.reshape(GRID_ROWS, GRID_COLUMNS, PITCH, PITCH, CHANNELS).transpose(0, 2, 1, 3, 4)

    return grid.reshape(GRID_ROWS * PITCH, GRID_COLUMNS * PITCH, CHANNELS)


def region_rows(output: np.ndarray) -> np.ndarray:
    """Return a box head's (1, C, 25, columns) output as one row of C values per region."""
    return output.reshape(output.shape[1], -1).T


def check_calibration(samples: Sequence[np.ndarray]) -> None:
    if any(sample.dtype != np.float32 or not np.isfinite(sample).all() for sample in samples):
        raise ValueError("Expected finite float32 calibration tensors")
