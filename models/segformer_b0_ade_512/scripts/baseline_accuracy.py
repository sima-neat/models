r"""Score SegFormer-B0's converted FP32 ONNX on ADE20K val with accuracy.py's images and mIoU.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md
sets up. --model-dir is the directory that step 4 of docs/getting-started.md writes. $dataset is a directory with
images/validation/ and annotations/validation/.

    python models/segformer_b0_ade_512/scripts/baseline_accuracy.py \
        --model-dir build/segformer_b0_ade_512/onnx \
        --dataset "ade20k-val=$dataset" \
        --output build/segformer_b0_ade_512/baseline

It writes reference.json and reference-metrics.yaml to build/segformer_b0_ade_512/baseline.

Use accuracy.py's image selection, label maps, nearest-neighbor alignment to each label grid, confusion matrix and
mIoU. Host operations stand in for two Neat steps:
- Preprocessing: calibration.py stretches each image to 512x512 with Pillow's bilinear filter and normalizes it with
  ImageNet statistics, in place of Neat's stretch and ImageNet preset.
- Decoding: the 128x128 class logits are interpolated bilinearly (align_corners=False) to the 1280x720 class map
  SegformerB0Ade512 returns before argmax, in place of Neat's native semantic segmentation decode.
Resize and interpolation rounding can differ from the DevKit.
"""

from __future__ import annotations

import contextlib
import time
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import IMAGE_SIZE, preprocess_image
from model_report import log, onnx_baseline
from utils.accuracy_helpers import log_progress, prefetched

INPUT = "pixel_values"
CLASS_COUNT = accuracy.CLASS_COUNT
LOGITS_SIZE = IMAGE_SIZE // 4
# SegformerB0Ade512's default class map, which accuracy.py aligns to each label grid.
OUTPUT_WIDTH, OUTPUT_HEIGHT = 1280, 720
# Scorers interpolate logits on worker threads while ONNX Runtime runs the next image.
SCORERS = 6


def _interpolation(source: int, target: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Source indices and weights of a bilinear resize with align_corners=False, as PyTorch interpolates."""
    position = np.maximum((np.arange(target) + 0.5) * (source / target) - 0.5, 0.0)
    low = np.minimum(np.floor(position).astype(np.int64), source - 1)
    high = np.minimum(low + 1, source - 1)

    return low, high, (position - low).astype(np.float32)


def candidate_classes(logits: np.ndarray) -> np.ndarray:
    """The classes whose interpolated logit can be the largest at some pixel, in ascending order.

    Every interpolated value is a weighted average of the four logits of the cell around it. In a cell, some class
    reaches at least the largest of the classes' smallest corners, and a class whose largest corner is below that
    cannot win there. Interpolating only the other classes therefore gives the same argmax, ties included.
    """
    top_left = logits[:, :-1, :-1]
    bottom_left = logits[:, 1:, :-1]
    top_right = logits[:, :-1, 1:]
    bottom_right = logits[:, 1:, 1:]

    floor = np.minimum(np.minimum(top_left, bottom_left), np.minimum(top_right, bottom_right)).max(axis=0)
    ceiling = np.maximum(np.maximum(top_left, bottom_left), np.maximum(top_right, bottom_right))

    return np.flatnonzero((ceiling >= floor).any(axis=(1, 2)))


def segment(logits: np.ndarray, height: int, width: int) -> np.ndarray:
    """Each pixel's class: the argmax of the CHW logits interpolated bilinearly to height x width."""
    if logits.shape != (CLASS_COUNT, LOGITS_SIZE, LOGITS_SIZE) or not np.isfinite(logits).all():
        raise ValueError(f"expected finite {CLASS_COUNT}x{LOGITS_SIZE}x{LOGITS_SIZE} logits, got {logits.shape}")

    logits = logits.astype(np.float32, copy=False)
    candidates = candidate_classes(logits)
    if candidates.size == 1:
        return np.full((height, width), candidates[0], np.uint8)

    left, right, across = _interpolation(LOGITS_SIZE, width)
    top, bottom, down = _interpolation(LOGITS_SIZE, height)
    down = down[:, None]

    # Resize one class at a time to bound memory. Strict comparison keeps the lowest class ID on ties.
    best = np.full((height, width), -np.inf, np.float32)
    classes = np.empty((height, width), np.uint8)

    for class_id in candidates:
        plane = logits[class_id]
        columns = plane[:, left] * (1 - across) + plane[:, right] * across
        scores = columns[top] * (1 - down) + columns[bottom] * down
        classes[scores > best] = class_id
        np.maximum(best, scores, out=best)

    return classes


def score_image(root: Path, image: Path, logits: np.ndarray) -> np.ndarray:
    """One image's confusion counts, from its [1, classes, 128, 128] logits, as accuracy.py scores the class map."""
    label = accuracy.label_map(root, image)
    classes = segment(logits[0], OUTPUT_HEIGHT, OUTPUT_WIDTH)
    aligned = accuracy.align_to_label(classes, label.shape)

    return accuracy.confusion(aligned, label)


def predict(session: ort.InferenceSession, root: Path, images: Sequence[Path]) -> np.ndarray:
    """Run the converted ONNX and sum each image's confusion counts, scored on the scorer threads."""

    def load_image(path: Path) -> np.ndarray:
        # The ONNX reads the NCHW layout of the image the MPK reads as HWC.
        image = preprocess_image(path.read_bytes())
        return image.transpose(2, 0, 1)[None]

    counts = np.zeros((CLASS_COUNT, CLASS_COUNT), np.int64)
    started = time.monotonic()

    with (
        contextlib.closing(prefetched(load_image, images)) as pixel_values,
        ThreadPoolExecutor(SCORERS) as scorers,
    ):
        pending: deque = deque()

        for count, (image, pixels) in enumerate(zip(images, pixel_values, strict=True), start=1):
            (logits,) = session.run(None, {INPUT: pixels})
            pending.append(scorers.submit(score_image, root, image, logits))

            while len(pending) > 2 * SCORERS:
                counts += pending.popleft().result()

            log_progress(count, len(images), started)

        while pending:
            counts += pending.popleft().result()

    return counts


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    root, images, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    if args.validate_only:
        images = images[:1]

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    counts = predict(session, root, images)

    if args.validate_only:
        return 0

    # accuracy.py reports pixel accuracy as a detail, not a metric.
    measured = accuracy.evaluate(counts)
    log(f"pixel accuracy {measured['pixel_accuracy']:.4f} over {measured['classes']} classes")
    metrics = {"miou": measured["miou"]}

    conditions = (
        f"{IMAGE_SIZE}x{IMAGE_SIZE} stretch, ImageNet-normalized; single scale; logits interpolated bilinearly to "
        f"{OUTPUT_WIDTH}x{OUTPUT_HEIGHT} before argmax, then nearest-neighbor to each label map"
    )
    onnx_baseline.save(args, {graph: session}, [image.stem for image in images], available, metrics, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
