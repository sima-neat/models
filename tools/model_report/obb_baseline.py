"""Score a DOTA oriented-box model's converted FP32 heads on the host through its own DevKit steps.

The YOLO11, YOLOv8 and YOLO26 OBB models share their windows, DOTA image draw and scorer, and differ in how one window
is decoded. Each model's baseline_accuracy.py passes its own accuracy.py, calibration.py, surgery.py and inference
class. preproc.letterbox and a decoder from this file stand in for Neat, and ONNX Runtime for the MPK.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from model_inputs import subset

from . import log, onnx_baseline, preproc
from .boxdecode import DFL_BINS, Selection, _cells, _grid, _sigmoid

# Keeps, per class, the boxes that rotated Fast-NMS keeps: (boxes, scores, classes, threshold) to their indices.
ClassNms = Callable[[np.ndarray, np.ndarray, np.ndarray, float], np.ndarray]


@dataclass(frozen=True)
class ObbBaseline:
    """One OBB model's host steps: its inference class and the stage scripts whose steps the baseline reuses.

    Attributes:
        model: The inference class. Its tile_windows(), window_image(), merge() and corners() run as infer() runs them.
        detections_type: inference.OrientedDetections, which accuracy.score() reads.
        accuracy: accuracy.py, for the DOTA paths, image count, prefetch and scorer.
        calibration: calibration.py, for the image reader, the window size and the window step.
        surgery: surgery.py, for the converted graph's input and head output names.
        decode: Stands in for Neat's box decoder: NCHW heads to rows [x, y, w, h, angle, score, class] in letterbox
            pixels.
    """

    model: Any
    detections_type: type
    accuracy: ModuleType
    calibration: ModuleType
    surgery: ModuleType
    decode: Callable[[list[np.ndarray]], np.ndarray]

    def main(self, script: str, doc: str, argv: list[str] | None) -> int:
        """Score the declared DOTA draw and save its DOTA Task 1 metrics."""
        args = onnx_baseline.parse_args(script, doc, argv)

        names, available = self.select_images(args.dataset_dir, args.limit)
        selected = names[:1] if args.validate_only else names

        graph = args.model_dir / "model.onnx"
        session = onnx_baseline.open_session(graph)

        detections = self.predict(session, args.dataset_dir / self.accuracy.IMAGES, selected)

        if args.validate_only:
            return 0

        if not any(len(found.scores) for found in detections.values()):
            raise SystemExit(f"{args.model_id} produced no detections on the selected DOTA images")

        metrics, _ = self.accuracy.score(detections, args.dataset_dir / self.accuracy.LABELS)
        measured = {name: metrics[name] for name in self.accuracy.METRICS}
        onnx_baseline.save(args, {graph: session}, names, available, measured, self.conditions())

        return 0

    def select_images(self, dataset: Path, limit: int | None) -> tuple[list[str], int]:
        """Return the val image names accuracy.py scores, in sample order, and the number available."""
        available = sorted(path.name for path in (dataset / self.accuracy.IMAGES).glob("*.jpg"))
        if len(available) != self.accuracy.VAL_IMAGES:
            raise SystemExit(f"expected {self.accuracy.VAL_IMAGES} DOTA-v1.0 val images, found {len(available)}")

        return subset.sample(available, limit), len(available)

    def predict(self, session: Any, image_dir: Path, names: list[str]) -> dict[str, Any]:
        """Collect each image's merged detections in sample order, decoding images ahead as accuracy.py does."""

        def load_image(name: str) -> np.ndarray:
            return self.calibration.decode_image((image_dir / name).read_bytes())

        detections = {}
        total = len(names)
        with contextlib.closing(self.accuracy.prefetched(load_image, names)) as images:
            for count, (name, image) in enumerate(zip(names, images, strict=True), start=1):
                detections[name] = self.detect(session, image)

                if count == 1 or count % 50 == 0 or count == total:
                    log(f"{count}/{total} images")

        return detections

    def detect(self, session: Any, image: np.ndarray) -> Any:
        """Run every window of one RGB image and merge their detections, as the model's infer() does."""
        height, width = image.shape[:2]
        windows = self.model.tile_windows(width, height)
        window_detections = [self._detect_window(session, image, window) for window in windows]

        merged = self.model.merge(np.concatenate(window_detections))
        boxes = merged[:, :5]

        return self.detections_type(
            boxes=boxes,
            corners=self.model.corners(boxes),
            scores=merged[:, 5],
            class_ids=merged[:, 6].astype(np.int64),
        )

    def _detect_window(self, session: Any, image: np.ndarray, window: tuple[int, int, int, int]) -> np.ndarray:
        """Letterbox and decode one window as Neat does, and return its rows in image pixels."""
        tile, origin = self.model.window_image(image, window)
        height, width = tile.shape[:2]
        size = self.calibration.IMAGE_SIZE

        pixels = preproc.letterbox(tile, size).astype(np.float32) / np.float32(255)
        batch = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
        rows = self.decode(onnx_baseline.run_heads(session, self.surgery, batch))

        gain, _, (left, top, _, _) = preproc.letterbox_geometry(width, height, size)
        rows[:, :2] = (rows[:, :2] - [left, top]) / gain + origin
        rows[:, 2:4] /= gain

        return rows

    def conditions(self) -> str:
        """Describe the windows and the model's own window selection and merge."""
        model, calibration = self.model, self.calibration
        windows = f"{calibration.IMAGE_SIZE}x{calibration.IMAGE_SIZE} windows every {calibration.TILE_STEP} pixels"

        if hasattr(model, "NMS_IOU"):
            selection = (
                f"best class per cell above {model.SCORE_THRESHOLD}, probabilistic-IoU Fast-NMS at {model.NMS_IOU}, "
                f"top {model.TOP_K} per window"
            )
        else:
            # YOLO26's end-to-end head ranks box-class pairs without NMS.
            selection = f"best {model.TOP_K} box-class pairs above {model.SCORE_THRESHOLD} per window"

        return f"{windows}, letterbox, {selection}, windows merged at IoU {model.MERGE_IOU}"


def decode_dfl_obb(
    heads: list[np.ndarray], strides: tuple[int, ...], selection: Selection, class_nms: ClassNms
) -> np.ndarray:
    """Return letterbox [x, y, w, h, angle, score, class] rows, best first, as Neat's YoloV8Obb decoder selects them.

    heads holds the NCHW DFL box logits, class logits, then angle logits, one level per stride in each group. Each
    cell keeps its best class. The angle is (sigmoid(logit) - 0.25) * pi. class_nms is the inference class's
    rotated Fast-NMS, which also merges the windows. It drops a box at the IoU threshold, where Neat keeps it.
    """
    levels = len(strides)
    box_heads, class_heads, angle_heads = heads[:levels], heads[levels : 2 * levels], heads[2 * levels :]
    distributions = _cells(box_heads, strides)
    logits = _cells(class_heads, strides)
    angle_logits = _cells(angle_heads, strides)[:, 0]
    centers, cell_strides = _grid(box_heads, class_heads, strides, offset=0.5)

    # The sigmoid keeps the order of logits, so the best logit names the best class.
    scores = _sigmoid(logits.max(axis=1))
    classes = logits.argmax(axis=1)
    (cells,) = np.nonzero(scores > selection.score_threshold)
    # Best first. Equal scores keep cell order.
    cells = cells[np.argsort(-scores[cells], kind="stable")]

    # Each side is a distribution over bins, and its expected bin is its distance from the cell center in cells.
    sides = distributions[cells].reshape(-1, 4, DFL_BINS).astype(np.float64)
    weights = np.exp(sides - sides.max(axis=2, keepdims=True))
    distances = (weights / weights.sum(axis=2, keepdims=True)) @ np.arange(DFL_BINS)

    angles = (_sigmoid(angle_logits[cells]) - 0.25) * np.pi
    boxes = _rotated_boxes(distances, angles, centers[cells], cell_strides[cells])
    rows = np.column_stack([boxes, scores[cells], classes[cells]])

    kept = np.sort(class_nms(boxes, scores[cells], classes[cells], selection.iou_threshold))

    return rows[kept[: selection.top_k]]


def decode_ltrb_obb(heads: list[np.ndarray], strides: tuple[int, ...], selection: Selection) -> np.ndarray:
    """Return letterbox [x, y, w, h, angle, score, class] rows, best first, as Neat's YoloV26Obb decoder selects them.

    heads holds the NCHW side distances in cells, class logits, then angles in radians, one level per stride in each
    group. The top_k cells with the best class scores are kept, then the top_k best cell-class pairs among them that
    score above the threshold. One cell can keep several classes, and there is no NMS.
    """
    levels = len(strides)
    box_heads, class_heads, angle_heads = heads[:levels], heads[levels : 2 * levels], heads[2 * levels :]
    distances = _cells(box_heads, strides).astype(np.float64)
    scores = _sigmoid(_cells(class_heads, strides))
    angles = _cells(angle_heads, strides)[:, 0].astype(np.float64)
    centers, cell_strides = _grid(box_heads, class_heads, strides, offset=0.5)

    # Best first. Equal scores keep cell order, then class order within a cell.
    best_cells = np.argsort(-scores.max(axis=1), kind="stable")[: selection.top_k]
    pair_scores = scores[best_cells].ravel()
    pairs = np.argsort(-pair_scores, kind="stable")[: selection.top_k]
    pairs = pairs[pair_scores[pairs] > selection.score_threshold]
    ranks, classes = np.divmod(pairs, scores.shape[1])
    cells = best_cells[ranks]

    boxes = _rotated_boxes(distances[cells], angles[cells], centers[cells], cell_strides[cells])

    return np.column_stack([boxes, pair_scores[pairs], classes])


def _rotated_boxes(distances: np.ndarray, angles: np.ndarray, centers: np.ndarray, strides: np.ndarray) -> np.ndarray:
    """Return [x, y, w, h, angle] rows in letterbox pixels from left, top, right and bottom distances in cells."""
    near, far = distances[:, :2], distances[:, 2:]

    # The box center is half the difference of opposite sides away from the cell center, in the box's rotated frame.
    cos, sin = np.cos(angles), np.sin(angles)
    along, across = ((far - near) / 2).T
    offsets = np.column_stack([along * cos - across * sin, along * sin + across * cos])

    return np.column_stack([(centers + offsets) * strides, (near + far) * strides, angles])
