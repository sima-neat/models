r"""Score YOLO26s's converted FP32 ONNX on a host with accuracy.py's COCO images and scoring.

By default, score all 5,000 val2017 images. Use the same sample, RGB reader, category mapping and COCO scorer
as accuracy.py. ONNX Runtime runs the six heads on the CPU.

OpenCV rounds the shorter side up for letterboxing. NumPy approximates BoxDecode with one class per cell,
Yolo26s's threshold and top K, no NMS, and separate rounding of box origins and sizes. Resize and sigmoid
rounding can differ from the DevKit.

Set dataset to the extracted coco-2017-val directory. From the repository root, with convert.py's output in
build/yolo26s/onnx/:

    python -m pip install -e .
    python -m pip install \
        -r models/yolo26s/scripts/requirements-accuracy.txt opencv-python-headless onnx onnxruntime
    python models/yolo26s/scripts/fp32_baseline_accuracy.py \
        --model build/yolo26s/onnx/model.onnx --dataset "coco-2017-val=$dataset" \
        --output build/yolo26s/fp32-baseline.json

It writes build/yolo26s/fp32-baseline.json. Add --limit 500 for a quick check on a seeded sample.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import accuracy
import cv2
import numpy as np
import onnxruntime
from calibration import FILL, decode_image
from inference import Yolo26s
from model_report import log
from surgery import IMAGE_SIZE, INPUT, OUTPUT_SHAPES, OUTPUTS, STRIDES


def preprocess(image: np.ndarray) -> np.ndarray:
    """Letterbox RGB pixels and return one normalized NCHW image."""
    height, width = image.shape[:2]
    longest_side = max(width, height)

    # Neat rounds the short side up. Calibration rounds it to the nearest pixel.
    resized_width = math.ceil(width * IMAGE_SIZE / longest_side)
    resized_height = math.ceil(height * IMAGE_SIZE / longest_side)
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)

    # Put an odd padding pixel on the right or bottom.
    left = (IMAGE_SIZE - resized_width) // 2
    top = (IMAGE_SIZE - resized_height) // 2
    canvas = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), FILL, dtype=np.uint8)
    canvas[top : top + resized_height, left : left + resized_width] = resized

    channels = canvas.transpose(2, 0, 1)
    batch = np.ascontiguousarray(channels[None], dtype=np.float32)

    return batch / 255.0


def decode_level(distances: np.ndarray, logits: np.ndarray, stride: int) -> np.ndarray:
    """Decode one class per cell and four distances from the cell center to the box edges."""
    classes = logits.argmax(axis=0)
    # Bound the exponential for very low scores without changing which cells pass the threshold.
    winning_logits = np.clip(logits.max(axis=0), -80, 80)
    scores = 1.0 / (1.0 + np.exp(-winning_logits))
    rows, columns = np.nonzero(scores >= Yolo26s.SCORE_THRESHOLD)

    left, top, right, bottom = distances[:, rows, columns]
    center_x = columns.astype(np.float32) + 0.5
    center_y = rows.astype(np.float32) + 0.5
    grid_corners = np.column_stack((center_x - left, center_y - top, center_x + right, center_y + bottom))
    corners = grid_corners * stride

    # Discard degenerate or sub-half-pixel boxes before they consume a detection slot.
    width, height = (corners[:, 2:] - corners[:, :2]).T
    keep = (width > 0) & (height > 0) & (width * height >= 0.5)
    boxes = np.column_stack((corners, scores[rows, columns], classes[rows, columns]))

    return boxes[keep].astype(np.float32)


def restore_image_coordinates(boxes: np.ndarray, width: int, height: int) -> None:
    """Map the selected boxes back to the original image in place."""
    original_size = np.array([width, height], dtype=np.float32)
    longest_side = max(width, height)
    scale = longest_side / IMAGE_SIZE
    padding = (longest_side - original_size) / 2

    start = np.clip(boxes[:, :2] * scale - padding, 0, original_size)
    end = np.clip(boxes[:, 2:4] * scale - padding, 0, original_size)

    # BoxDecode rounds the origin and extent separately. Rounding the far corner can shift it by one pixel.
    origin = np.floor(start + 0.5)
    extent = np.floor(end - start + 0.5)
    boxes[:, :2] = origin
    boxes[:, 2:4] = origin + extent


def decode(head_tensors: list[np.ndarray], width: int, height: int) -> np.ndarray:
    """Return original-image [x1, y1, x2, y2, score, class_index] rows as Yolo26s.infer does."""
    heads = dict(zip(OUTPUTS, head_tensors, strict=True))
    for name, head in heads.items():
        expected_shape = OUTPUT_SHAPES[name]
        if list(head.shape) != expected_shape or head.dtype != np.float32:
            raise ValueError(f"{name}: expected float32 {expected_shape}, got {head.dtype} {head.shape}")

        if not np.isfinite(head).all():
            raise ValueError(f"{name} contains non-finite values")

    levels = []
    for level, stride in enumerate(STRIDES):
        distances = heads[f"bbox_{level}"][0]
        logits = heads[f"class_logit_{level}"][0]
        levels.append(decode_level(distances, logits, stride))

    candidates = np.concatenate(levels)
    order = np.argsort(-candidates[:, 4], kind="stable")
    boxes = candidates[order[: Yolo26s.TOP_K]]
    restore_image_coordinates(boxes, width, height)

    return boxes


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="the converted model.onnx")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics")
    parser.add_argument("--limit", type=int, help="score a seeded sample of images, for a quick check")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if not args.dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")
    args.dataset_dir = Path(dataset_dir)

    return args


def predict(
    session: onnxruntime.InferenceSession,
    image_dir: Path,
    records: list[dict],
    categories: np.ndarray,
) -> np.ndarray:
    """Collect reference COCO result rows in dataset order."""

    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        image = decode_image(path.read_bytes())
        expected = (record["height"], record["width"])

        if image.shape[:2] != expected:
            raise ValueError(f"{path}: expected COCO image dimensions {expected}, got {image.shape[:2]}")

        return preprocess(image)

    rows = []
    total = len(records)

    started = time.monotonic()
    with contextlib.closing(accuracy.prefetched(load_image, records)) as images:
        for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
            head_tensors = session.run(OUTPUTS, {INPUT: image})
            boxes = decode(head_tensors, record["width"], record["height"])
            rows.append(accuracy.coco_rows(boxes, record["id"], categories))

            if count == 1 or count % 250 == 0 or count == total:
                ms_per_image = (time.monotonic() - started) * 1000 / count
                log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")

    return np.concatenate(rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    ground_truth, image_ids, available, categories = accuracy.load_dataset(args.dataset_dir, args.limit)
    session = onnxruntime.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    records = ground_truth.loadImgs(image_ids)

    detections = predict(session, args.dataset_dir / accuracy.IMAGES, records, categories)
    if not len(detections):
        raise SystemExit("YOLO26s produced no detections on the selected COCO images")

    stats, _ = accuracy.evaluate(ground_truth, detections, image_ids)

    rounded = {name: round(value, 4) for name, value in stats.items()}
    output = {
        "dataset": args.dataset_id,
        "images": len(records),
        "available_images": available,
        "detections": len(detections),
        "conditions": (
            f"{IMAGE_SIZE}x{IMAGE_SIZE} letterbox, one class per cell, "
            f"top {Yolo26s.TOP_K}, threshold {Yolo26s.SCORE_THRESHOLD}, no NMS"
        ),
        "metrics": rounded,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rounded))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
