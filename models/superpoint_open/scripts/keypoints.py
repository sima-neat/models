"""SuperPoint's image preprocessing and the CPU decode of its raw heads, as superpoint_pytorch.py decodes them.

NumPy and OpenCV only, so the conversion check, the compile gate and the DevKit accuracy stage share one reference.
"""

from __future__ import annotations

import numpy as np

HEIGHT, WIDTH = 480, 640
CELL = 8
KEYPOINT_CHANNELS = CELL * CELL + 1
DESCRIPTOR_SIZE = 256
# superpoint_pytorch.py's SuperPoint defaults at the pinned rpautrat/SuperPoint commit.
KEYPOINT_THRESHOLD = 0.005
NMS_RADIUS = 4
BORDER = 4


def decode_image(content: bytes) -> np.ndarray:
    """Decode an encoded image to RGB, ignoring EXIF orientation as COCO does."""
    import cv2

    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("could not decode image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def preprocess(image: np.ndarray) -> np.ndarray:
    """Return the model input for an RGB image: 640x480 grayscale scaled to [0, 1], HW float32.

    Resizes first, then mixes RGB with NTSC weights, as models/superpoint does, so both packages take one input.
    """
    import cv2

    resized = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA).astype(np.float32) / np.float32(255)
    return resized @ np.array([0.2989, 0.5870, 0.1140], dtype=np.float32)


def _max_pool(values: np.ndarray, radius: int) -> np.ndarray:
    """max_pool2d with a (2r+1) window, stride 1 and -inf padding, separably."""
    height, width = values.shape
    padded = np.pad(values, radius, constant_values=-np.inf)
    rows = padded[:height].copy()
    for offset in range(1, 2 * radius + 1):
        np.maximum(rows, padded[offset:offset + height], out=rows)
    pooled = rows[:, :width].copy()
    for offset in range(1, 2 * radius + 1):
        np.maximum(pooled, rows[:, offset:offset + width], out=pooled)
    return pooled


def simple_nms(scores: np.ndarray, radius: int = NMS_RADIUS) -> np.ndarray:
    """superpoint_pytorch.py's batched_nms on one [H, W] score map."""
    zeros = np.zeros_like(scores)
    max_mask = scores == _max_pool(scores, radius)
    for _ in range(2):
        suppressed = _max_pool(max_mask.astype(scores.dtype), radius) > 0
        suppressed_scores = np.where(suppressed, zeros, scores)
        max_mask |= (suppressed_scores == _max_pool(suppressed_scores, radius)) & ~suppressed
    return np.where(max_mask, scores, zeros)


def score_map(logits: np.ndarray) -> np.ndarray:
    """Turn [65, H/8, W/8] keypoint logits into the [H, W] map of keypoint scores after NMS."""
    logits = np.asarray(logits, dtype=np.float32)
    exp = np.exp(logits - logits.max(0, keepdims=True))
    probabilities = (exp / exp.sum(0, keepdims=True))[:-1]
    cells_y, cells_x = probabilities.shape[1:]
    scores = probabilities.transpose(1, 2, 0).reshape(cells_y, cells_x, CELL, CELL)
    return simple_nms(scores.transpose(0, 2, 1, 3).reshape(cells_y * CELL, cells_x * CELL))


def _sample_bilinear(dense: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear samples of a [C, H, W] map at cell coordinates (x, y), reading zeros outside the grid, normalized."""
    channels, height, width = dense.shape
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    sampled = np.zeros((len(x), channels), np.float32)
    for dx in (0, 1):
        for dy in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            weight = (1 - np.abs(x - xi)) * (1 - np.abs(y - yi))
            valid = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
            sampled[valid] += weight[valid, None] * dense[:, yi[valid], xi[valid]].T
    return sampled / np.maximum(np.linalg.norm(sampled, axis=1, keepdims=True), 1e-12)


def _unit(raw_descriptors: np.ndarray) -> np.ndarray:
    dense = np.asarray(raw_descriptors, dtype=np.float32)
    return dense / np.maximum(np.linalg.norm(dense, axis=0, keepdims=True), 1e-12)


def sample_descriptors(keypoints: np.ndarray, raw_descriptors: np.ndarray) -> np.ndarray:
    """L2-normalize [256, H/8, W/8] coarse descriptors, sample them bilinearly at the keypoints, normalize again.

    superpoint_pytorch.py samples with grid_sample(align_corners=False) at (x + 0.5) / (8 * width) on the -1..1 grid,
    which is cell coordinate (x + 0.5) / 8 - 0.5, and reads zeros outside the grid.
    """
    x, y = (keypoints[:, 0] + 0.5) / CELL - 0.5, (keypoints[:, 1] + 0.5) / CELL - 0.5
    return _sample_bilinear(_unit(raw_descriptors), x, y)


def sample_descriptors_lightglue(keypoints: np.ndarray, raw_descriptors: np.ndarray) -> np.ndarray:
    """sample_descriptors at LightGlue's coordinates, as Neat's LightGlueV1 profile samples.

    cvg/LightGlue's SuperPoint samples with grid_sample(align_corners=True) at (x - 3.5) / (8 * width - 4.5) on the
    0..1 grid, which is cell coordinate (x - 3.5) / (8 * width - 4.5) * (width - 1).
    """
    unit = _unit(raw_descriptors)
    _, height, width = unit.shape
    x = (keypoints[:, 0] - CELL / 2 + 0.5) / (CELL * width - CELL / 2 - 0.5) * (width - 1)
    y = (keypoints[:, 1] - CELL / 2 + 0.5) / (CELL * height - CELL / 2 - 0.5) * (height - 1)
    return _sample_bilinear(unit, x, y)


def select_keypoints(scores: np.ndarray, descriptors: np.ndarray, threshold: float = KEYPOINT_THRESHOLD,
                     limit: int | None = None, sample=sample_descriptors) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keypoints of an [H, W] score map after NMS: (x, y) pixels above the threshold and off the border, their scores,
    and the [256, H/8, W/8] descriptors sampled there.

    Without a limit the keypoints keep upstream's row-major order; with one, the best `limit` come best first.
    """
    ys, xs = np.nonzero(scores > threshold)
    inside = (ys >= BORDER) & (ys < scores.shape[0] - BORDER) & (xs >= BORDER) & (xs < scores.shape[1] - BORDER)
    ys, xs = ys[inside], xs[inside]
    values = scores[ys, xs]
    if limit is not None:
        order = np.argsort(-values, kind="stable")[:limit]
        ys, xs, values = ys[order], xs[order], values[order]
    keypoints = np.stack([xs, ys], axis=1).astype(np.float32)
    return keypoints, values.astype(np.float32), sample(keypoints, descriptors)


def decode(logits: np.ndarray, raw_descriptors: np.ndarray, threshold: float = KEYPOINT_THRESHOLD,
           limit: int | None = None, sample=sample_descriptors) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode one image's channels-first raw heads: (x, y) pixel keypoints, scores and unit descriptors."""
    return select_keypoints(score_map(logits), raw_descriptors, threshold, limit, sample)


def synthetic_image(seed: int) -> np.ndarray:
    """A seeded [H, W] grayscale scene of overlapping shapes, rich in corners, for checks that need no dataset."""
    import cv2

    rng = np.random.RandomState(seed)
    image = np.full((HEIGHT, WIDTH), rng.uniform(0.2, 0.8), np.float32)
    for _ in range(40):
        x, y = rng.randint(0, WIDTH), rng.randint(0, HEIGHT)
        w, h = rng.randint(20, 160), rng.randint(20, 120)
        corners = cv2.boxPoints(((x, y), (w, h), rng.uniform(0, 90))).astype(np.int32)
        cv2.fillConvexPoly(image, corners, float(rng.uniform(0, 1)))
    return cv2.GaussianBlur(image, (3, 3), 0.8)
