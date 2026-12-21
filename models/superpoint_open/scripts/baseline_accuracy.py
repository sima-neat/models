r"""Score SuperPoint Open's converted FP32 ONNX on HPatches val with accuracy.py's pairs and scorer.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md
sets up. --model-dir is the directory that step 4 of docs/getting-started.md writes. $dataset is a directory with val/.

    python models/superpoint_open/scripts/baseline_accuracy.py \
        --model-dir build/superpoint_open/onnx \
        --dataset "hpatches-val=$dataset" \
        --output build/superpoint_open/baseline

It writes reference.json and reference-metrics.yaml to build/superpoint_open/baseline.

Use accuracy.py's sequence selection, RGB reader, homographies, repeatability and homography scorer. The 640x480
grayscale input is prepared as for calibration, with OpenCV's area filter before the channels are mixed. SuperpointOpen
mixes the channels first and Neat then resizes with its antialiased bilinear filter, so pixels differ slightly. NumPy
stands in for Neat's MagicLeapDemoV1 decoder with Magic Leap's demo settings and SuperpointOpen's default top 1000
keypoints. Its rounding and tie order can differ from the DevKit. Each selected sample is one sequence of five pairs.
"""

from __future__ import annotations

from collections.abc import Callable

import accuracy
import numpy as np
import onnxruntime as ort
from keypoints import CELL, preprocess
from model_report import onnx_baseline
from surgery import INPUT, OUTPUTS

# Copied from models/superpoint/scripts/baseline_accuracy.py: both packages run Neat's MagicLeapDemoV1 decode.
# Magic Leap's demo decode (SuperPointPretrainedNetwork's SuperPointFrontend), which MagicLeapDemoV1 follows.
TOP_K = 1_000
THRESHOLD = 0.015
NMS_RADIUS = 4
BORDER = 4


def score_map(logits: np.ndarray) -> np.ndarray:
    """The demo's [H, W] keypoint scores: exp over each cell's 65 logits, divided by their sum plus 1e-5."""
    dense = np.exp(logits.astype(np.float64))
    dense = dense / (dense.sum(0) + 1e-5)

    cells_y, cells_x = logits.shape[1:]
    scores = dense[:-1].transpose(1, 2, 0).reshape(cells_y, cells_x, CELL, CELL)

    return scores.transpose(0, 2, 1, 3).reshape(cells_y * CELL, cells_x * CELL).astype(np.float32)


def grid_nms(xs: np.ndarray, ys: np.ndarray, scores: np.ndarray, height: int, width: int) -> np.ndarray:
    """The demo's greedy NMS: keep the best remaining point and suppress its (2r+1)-square neighbourhood.

    Returns the indices of the kept points, best first.
    """
    order = np.argsort(-scores, kind="stable")
    occupied = np.zeros((height + 2 * NMS_RADIUS, width + 2 * NMS_RADIUS), bool)
    occupied[ys + NMS_RADIUS, xs + NMS_RADIUS] = True
    kept = []

    for index in order:
        x, y = xs[index] + NMS_RADIUS, ys[index] + NMS_RADIUS
        if occupied[y, x]:
            kept.append(index)
            occupied[y - NMS_RADIUS : y + NMS_RADIUS + 1, x - NMS_RADIUS : x + NMS_RADIUS + 1] = False

    return np.array(kept, int)


def sample_descriptors(keypoints: np.ndarray, raw_descriptors: np.ndarray) -> np.ndarray:
    """The demo's descriptors: bilinear samples of the L2-normalized coarse map at each keypoint, normalized again."""
    dense = raw_descriptors / np.maximum(np.linalg.norm(raw_descriptors, axis=0, keepdims=True), 1e-12)
    channels, cells_y, cells_x = dense.shape

    u = keypoints[:, 0] / (cells_x * CELL) * (cells_x - 1)
    v = keypoints[:, 1] / (cells_y * CELL) * (cells_y - 1)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)

    sampled = np.zeros((len(keypoints), channels), np.float32)
    for du in (0, 1):
        for dv in (0, 1):
            ui, vi = np.clip(u0 + du, 0, cells_x - 1), np.clip(v0 + dv, 0, cells_y - 1)
            weight = (1 - np.abs(u - (u0 + du))) * (1 - np.abs(v - (v0 + dv)))
            sampled += weight[:, None] * dense[:, vi, ui].T

    return sampled / np.maximum(np.linalg.norm(sampled, axis=1, keepdims=True), 1e-12)


def decode(logits: np.ndarray, raw_descriptors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One image's channels-first heads to (x, y) keypoints, scores and unit descriptors, best first."""
    if not np.isfinite(logits).all() or not np.isfinite(raw_descriptors).all():
        raise ValueError("SuperPoint returned non-finite features")

    scores = score_map(logits)
    height, width = scores.shape
    ys, xs = np.nonzero(scores >= THRESHOLD)

    kept = grid_nms(xs, ys, scores[ys, xs], height, width)
    xs, ys = xs[kept], ys[kept]

    inside = (xs >= BORDER) & (xs < width - BORDER) & (ys >= BORDER) & (ys < height - BORDER)
    xs, ys = xs[inside][:TOP_K], ys[inside][:TOP_K]

    keypoints = np.stack([xs, ys], axis=1).astype(np.float32)
    descriptors = sample_descriptors(keypoints, raw_descriptors.astype(np.float32))

    if not np.allclose(np.linalg.norm(descriptors, axis=1), 1):
        raise ValueError("expected unit-length SuperPoint descriptors")

    return keypoints, scores[ys, xs], descriptors


def features(session: ort.InferenceSession) -> Callable[[np.ndarray], tuple]:
    """Decoded features of one RGB image, the callable accuracy.evaluate scores."""

    def features_of(frame_rgb: np.ndarray) -> tuple:
        image = preprocess(frame_rgb)
        logits, descriptors = session.run(OUTPUTS, {INPUT: image[None, None]})

        return decode(logits[0], descriptors[0])

    return features_of


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    sequences = accuracy.load_dataset(args.dataset_dir, args.limit)
    if args.validate_only:
        sequences = sequences[:1]

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    metrics, keypoints = accuracy.evaluate(map(accuracy.load_sequence, sequences), len(sequences), features(session))

    if args.validate_only:
        return 0

    conditions = (
        f"640x480 grayscale; Magic Leap's demo decode in NumPy, threshold {THRESHOLD}, NMS radius {NMS_RADIUS}, "
        f"at most {TOP_K} keypoints, {keypoints} per image on average; {len(accuracy.TARGETS)} pairs per sequence"
    )
    names = [sequence.name for sequence in sequences]
    onnx_baseline.save(args, {graph: session}, names, accuracy.SEQUENCES, metrics, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
