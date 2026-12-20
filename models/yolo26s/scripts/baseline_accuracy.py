r"""Score YOLO26s's six converted FP32 heads on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolo26s/scripts/requirements-accuracy.txt

    python models/yolo26s/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader, category mapping and COCO scorer. OpenCV and NumPy
stand in for Neat's letterbox and YoloV26 BoxDecode. Resize and sigmoid rounding can differ from
the DevKit. Each cell contributes at most one class, without NMS.
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path

import accuracy
import cv2
import numpy as np
import onnxruntime as ort
from calibration import FILL, decode_image
from inference import Yolo26s
from model_report import log, onnx_baseline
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


def predict(
    session: ort.InferenceSession,
    image_dir: Path,
    records: list[dict],
    categories: np.ndarray,
) -> np.ndarray:
    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        image = decode_image(path.read_bytes())
        expected = (record["height"], record["width"])

        if image.shape[:2] != expected:
            raise ValueError(f"{path}: expected COCO image dimensions {expected}, got {image.shape[:2]}")

        return preprocess(image)

    rows = []
    total = len(records)
    with contextlib.closing(accuracy.prefetched(load_image, records)) as images:
        for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
            head_tensors = session.run(OUTPUTS, {INPUT: image})
            boxes = decode(head_tensors, record["width"], record["height"])
            rows.append(accuracy.coco_rows(boxes, record["id"], categories))

            if count == 1 or count % 250 == 0 or count == total:
                log(f"{count}/{total} images")

    return np.concatenate(rows)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available, categories = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    detections = predict(session, args.dataset_dir / accuracy.IMAGES, records, categories)

    if args.validate_only:
        return 0

    if not len(detections):
        raise SystemExit("YOLO26s produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)

    conditions = (
        f"{IMAGE_SIZE}x{IMAGE_SIZE} letterbox, one class per cell, "
        f"top {Yolo26s.TOP_K}, threshold {Yolo26s.SCORE_THRESHOLD}, no NMS"
    )
    onnx_baseline.save(args, {graph: session}, image_ids, available, metrics, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
