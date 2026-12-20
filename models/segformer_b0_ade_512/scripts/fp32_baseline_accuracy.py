r"""Score SegFormer-B0's converted FP32 ONNX on a host, with the reference interpolation of its logits.

It shares ADE20K validation discovery, seeded sampling, image prefetching, label loading and scoring with
accuracy.py. Both accumulate a confusion matrix and compute mIoU and pixel accuracy over the same images. model.yaml
publishes the result as the reference_metrics entry with origin fp32_baseline, scored on all 2000 validation images,
which is what the script scores without --limit.

Two steps differ from accuracy.py:
- Preprocessing: Pillow stretches each image bilinearly to 512x512 on the host and normalizes it with ImageNet
  statistics (calibration.preprocess_image), in place of Neat's on-device preprocessing.
- Execution and decoding: ONNX Runtime runs the FP32 graph on the CPU, and the 128x128 class logits are interpolated
  bilinearly (align_corners=False, as SegformerImageProcessor does) to each label map's original size before argmax,
  in place of Neat's native 1280x720 semantic decode and nearest-neighbor label alignment.

Set dataset to the extracted ade20k-val directory. From the repository root, with convert.py's output in
build/segformer_b0_ade_512/onnx/:

    python -m pip install --no-deps -e .
    python -m pip install -r models/segformer_b0_ade_512/scripts/requirements-accuracy.txt onnxruntime
    python models/segformer_b0_ade_512/scripts/fp32_baseline_accuracy.py \
        --onnx build/segformer_b0_ade_512/onnx/model.onnx --dataset "ade20k-val=$dataset" \
        --output build/segformer_b0_ade_512/fp32-baseline.json

It writes build/segformer_b0_ade_512/fp32-baseline.json.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import preprocess_image
from model_report import log
from PIL import Image

CLASS_COUNT = accuracy.CLASS_COUNT
IMAGE_SIZE = 512  # same as calibration.IMAGE_SIZE
LOGITS_SIZE = IMAGE_SIZE // 4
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


def channels_first(output: np.ndarray) -> np.ndarray:
    """The logits as CHW, from a channels-last or channels-first output with or without its batch axis."""
    logits = np.asarray(output)
    if logits.ndim == 4 and logits.shape[0] == 1:
        logits = logits[0]

    if logits.shape == (LOGITS_SIZE, LOGITS_SIZE, CLASS_COUNT):
        return logits.transpose(2, 0, 1)

    if logits.shape == (CLASS_COUNT, LOGITS_SIZE, LOGITS_SIZE):
        return logits

    raise ValueError(f"unexpected logits shape {np.shape(output)}")


def score_image(root: Path, image: Path, logits: np.ndarray) -> np.ndarray:
    """One image's confusion counts, from its logits in either layout."""
    label = accuracy.label_map(root, image)
    classes = segment(channels_first(logits), *label.shape)

    return accuracy.confusion(classes, label)


def predict(onnx: Path, root: Path, images: Sequence[Path]) -> np.ndarray:
    """Run the converted ONNX on the CPU and sum each image's confusion counts, scored on the scorer threads."""

    def load_image(path: Path) -> np.ndarray:
        # The ONNX reads the NCHW layout of the image the MPK reads as HWC.
        image = preprocess_image(path.read_bytes())
        return image.transpose(2, 0, 1)[None]

    session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    (input_name,) = [value.name for value in session.get_inputs()]

    counts = np.zeros((CLASS_COUNT, CLASS_COUNT), np.int64)
    total = len(images)

    started = time.monotonic()
    pixel_values = accuracy.prefetched(load_image, images)

    with ThreadPoolExecutor(SCORERS) as scorers:
        pending: deque = deque()

        for count, (image, pixels) in enumerate(zip(images, pixel_values, strict=True), start=1):
            logits = session.run(None, {input_name: pixels})[0]
            pending.append(scorers.submit(score_image, root, image, logits))

            while len(pending) > 2 * SCORERS:
                counts += pending.popleft().result()

            if count == 1 or count % 250 == 0 or count == total:
                ms_per_image = (time.monotonic() - started) * 1000 / count
                log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")

        while pending:
            counts += pending.popleft().result()

    return counts


def parse_args(argv: list[str] | None) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True, help="the converted model.onnx")
    parser.add_argument(
        "--dataset", type=accuracy.parse_dataset, required=True, help=f"{accuracy.DATASET}=<extracted directory>"
    )
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")

    return parser, parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    parser, args = parse_args(argv)

    try:
        root, images, _ = accuracy.load_dataset(args.dataset, args.limit)
    except ValueError as error:
        parser.error(str(error))

    log(f"FP32 baseline with Pillow {Image.__version__}, NumPy {np.__version__}, ONNX Runtime {ort.__version__}")
    counts = predict(args.onnx, root, images)

    measured = accuracy.evaluate(counts)

    rounded = {"miou": round(measured["miou"], 4), "pixel_accuracy": round(measured["pixel_accuracy"], 4)}
    output = {"dataset": accuracy.DATASET, "images": len(images), "metrics": rounded}

    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rounded))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
