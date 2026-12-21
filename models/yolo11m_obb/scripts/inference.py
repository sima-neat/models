"""Find objects as rotated boxes in one aerial image with YOLO11m-obb on a Modalix DevKit.

Activate the PyNeat environment and unzip the model package into obb/. Then run

    python inference.py --model-package-dir obb --input aerial.jpg

Each line lists a detection scoring at least 0.25: its DOTA class name, score, rotated box as centre x, centre y,
width, height in image pixels and angle in radians, and its four corners.

The image is cut into overlapping 1024x1024 windows. Neat letterboxes each window, runs the network and decodes its
rotated boxes. NumPy then merges the windows' detections.
"""

# Copied from models/yolov8n_obb/scripts/inference.py

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# The FP32 baseline cuts and merges windows on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None

IMAGE_SIZE = 1024
FILL = 114
# Ultralytics' DOTA split cuts 1024-pixel windows that overlap by 200 pixels.
TILE_STEP = IMAGE_SIZE - 200
# DOTA-v1.0 classes in the checkpoint's class order, spelled as in the label files.
CLASSES = (
    "plane ship storage-tank baseball-diamond tennis-court basketball-court ground-track-field harbor "
    "bridge large-vehicle small-vehicle helicopter roundabout soccer-ball-field swimming-pool"
).split()
# The CLI prints only confident detections. infer() returns every kept detection, as DOTA scoring needs.
DISPLAY_SCORE = 0.25


class Yolo11mObb:
    """Runs YOLO11m-obb rotated-box detection on whole aerial images on a Modalix DevKit.

    infer() takes a whole image and returns merged detections. tile_windows(), window_image() and merge() expose its
    CPU steps, so the host baseline runs the same ones.

    Attributes:
        model: Configured pyneat.Model with Neat letterbox preprocessing and YoloV8Obb box decode, which YOLO11 shares
            with YOLOv8. It takes one RGB window from window_image().
    """

    # Ultralytics' OBB validation settings, which keep the low scores that DOTA's precision-recall curves need. The
    # decoder scores only the best class of each cell, then runs class-wise Fast-NMS on probabilistic IoU.
    SCORE_THRESHOLD = 0.01
    NMS_IOU = 0.7
    TOP_K = 300
    # Ultralytics merges the windows of an image with Fast-NMS on probabilistic IoU at 0.3, one class at a time.
    MERGE_IOU = 0.3
    # Fast-NMS compares at most this many boxes at a time against every higher-scoring box, to bound memory.
    MERGE_BLOCK = 256

    def __init__(self, model_package_dir: str | Path) -> None:
        """Loads the model package and configures Neat preprocessing and box decode.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
        """
        mpk = self._find_mpk(Path(model_package_dir))

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = IMAGE_SIZE
        options.preprocess.input_max_height = IMAGE_SIZE
        options.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        # The default mean 0 and stddev 1, marked explicit, turn normalization on: pixels / 255.
        options.preprocess.normalize.has_explicit_stats = True

        options.decode_type = pyneat.BoxDecodeType.YoloV8Obb
        options.top_k = self.TOP_K
        options.score_threshold = self.SCORE_THRESHOLD
        options.nms_iou_threshold = self.NMS_IOU

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> Yolo11mObb:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the runner and keep the configured model available for benchmarking."""
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, image_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> OrientedDetections:
        """Runs every window of one RGB image synchronously and merges their detections.

        Args:
            image_rgb: HWC uint8 RGB image of any size.
            timeout_ms: Per-window inference timeout in milliseconds.

        Returns:
            The objects in the image, in image pixels, best score first within each class.
        """
        _validate_image(image_rgb)
        if timeout_ms <= 0:
            raise ValueError(f"timeout_ms must be positive, got {timeout_ms}")

        height, width = image_rgb.shape[:2]
        window_detections = []

        for window in self.tile_windows(width, height):
            tile, origin = self.window_image(image_rgb, window)
            detections = self._detect(tile, timeout_ms)

            # Neat has undone its letterbox, so the boxes are in tile pixels.
            detections[:, :2] += origin
            window_detections.append(detections)

        merged = self.merge(np.concatenate(window_detections))

        boxes = merged[:, :5]
        return OrientedDetections(
            boxes=_owned(boxes, np.float64),
            corners=_owned(self.corners(boxes), np.float64),
            scores=_owned(merged[:, 5], np.float64),
            class_ids=_owned(merged[:, 6], np.int64),
        )

    @staticmethod
    def tile_windows(width: int, height: int) -> list[tuple[int, int, int, int]]:
        """Return the (x0, y0, x1, y1) windows of Ultralytics' DOTA split for one image, in its order.

        A side up to IMAGE_SIZE gets one window from 0, which the crop ends at the image edge. A longer side gets
        windows every TILE_STEP pixels, the last moved back to end at the edge. Same as calibration.tile_windows.
        """

        def starts(size: int) -> list[int]:
            if size <= IMAGE_SIZE:
                return [0]
            values = [TILE_STEP * index for index in range(math.ceil((size - IMAGE_SIZE) / TILE_STEP + 1))]
            values[-1] = min(values[-1], size - IMAGE_SIZE)
            return values

        return [(x, y, x + IMAGE_SIZE, y + IMAGE_SIZE) for x in starts(width) for y in starts(height)]

    @staticmethod
    def window_image(image_rgb: np.ndarray, window: tuple[int, int, int, int]) -> tuple[np.ndarray, tuple[int, int]]:
        """Cut one window for the model.

        Returns:
            An owned HWC uint8 RGB tile of at most 1024x1024, and the (x, y) image position of its top-left pixel. The
            crop ends at the image edge. A crop shorter than 1024 on both sides comes centered on a gray square.
        """
        x0, y0, x1, y1 = window
        crop = image_rgb[y0:y1, x0:x1]
        height, width = crop.shape[:2]
        side = max(height, width)
        if side == IMAGE_SIZE:
            return crop.copy(), (x0, y0)

        # Rotated boxes need one scale for both sides. Neat scales this crop up, and only a square avoids rounding.
        left, top = (side - width) // 2, (side - height) // 2
        right, bottom = side - width - left, side - height - top
        tile = cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(FILL, FILL, FILL))

        return tile, (x0 - left, y0 - top)

    @classmethod
    def merge(cls, detections: np.ndarray) -> np.ndarray:
        """Merge an image's window detections class by class, as Ultralytics' DOTA merge does with a class offset."""
        return detections[cls.class_nms(detections[:, :5], detections[:, 5], detections[:, 6], cls.MERGE_IOU)]

    @classmethod
    def class_nms(cls, boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, threshold: float) -> np.ndarray:
        """Return the indices Fast-NMS keeps within each class, in ascending class order, best score first.

        Ultralytics offsets each class by 7680 px so one Fast-NMS never suppresses across classes. probiou between
        boxes that far apart is about 0, so running Fast-NMS one class at a time keeps the same boxes.
        """
        kept = [np.zeros(0, dtype=np.int64)]
        for label in np.unique(labels):
            members = np.flatnonzero(labels == label)
            kept.append(members[cls._fast_nms(boxes[members], scores[members], threshold)])

        return np.concatenate(kept)

    @staticmethod
    def corners(boxes: np.ndarray) -> np.ndarray:
        """Ultralytics' xywhr2xyxyxyxy: the four corners of each rotated box, shape (n, 4, 2)."""
        cos, sin = np.cos(boxes[:, 4]), np.sin(boxes[:, 4])
        along = np.stack([boxes[:, 2] / 2 * cos, boxes[:, 2] / 2 * sin], axis=1)[:, None]
        across = np.stack([-boxes[:, 3] / 2 * sin, boxes[:, 3] / 2 * cos], axis=1)[:, None]
        signs_along = np.array([1, 1, -1, -1])[None, :, None]
        signs_across = np.array([1, -1, -1, 1])[None, :, None]
        return boxes[:, None, :2] + signs_along * along + signs_across * across

    def _detect(self, tile: np.ndarray, timeout_ms: int) -> np.ndarray:
        """Run one window on the cached runner and return rows [x, y, w, h, angle, score, class] in tile pixels."""
        tensor = pyneat.Tensor.from_numpy(tile, copy=True, image_format=pyneat.PixelFormat.RGB)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except Exception:
            # A failed or timed-out run can leave its window in the runner, so the next call builds a fresh one.
            self.close()
            raise

        decoded = pyneat.decode_obb(outputs)
        if len(decoded) != 1:
            raise RuntimeError(f"expected one oriented-box tensor, got {len(decoded)}")

        fields = (decoded[0].geometry, decoded[0].scores, decoded[0].class_ids)
        geometry, scores, class_ids = (field.to_numpy(copy=False) for field in fields)
        if not (np.isfinite(geometry).all() and np.isfinite(scores).all()):
            raise RuntimeError("YOLO11m-obb returned non-finite detections")
        if ((class_ids < 0) | (class_ids >= len(CLASSES))).any():
            raise RuntimeError("YOLO11m-obb returned an invalid class index")

        return np.column_stack([geometry, scores, class_ids]).astype(np.float64)

    @classmethod
    def _fast_nms(cls, boxes: np.ndarray, scores: np.ndarray, threshold: float) -> np.ndarray:
        """Return the indices Ultralytics' Fast-NMS keeps, highest score first.

        A box is dropped when any higher-scoring box overlaps it by threshold or more, even one that is dropped
        itself.
        """
        order = np.argsort(-scores, kind="stable")
        boxes = boxes[order]
        keep = np.ones(len(boxes), dtype=bool)
        for start in range(0, len(boxes), cls.MERGE_BLOCK):
            stop = min(start + cls.MERGE_BLOCK, len(boxes))
            higher = np.arange(stop)[:, None] < np.arange(start, stop)
            keep[start:stop] = ~((_probiou(boxes[:stop], boxes[start:stop]) >= threshold) & higher).any(axis=0)

        return order[keep]

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        """Find the single YOLO11m-obb archive in the extracted package."""
        if not model_package_dir.is_dir():
            hint = ". Unzip the downloaded package first" if model_package_dir.suffix.lower() == ".zip" else ""
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}{hint}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) == 1:
            mpk = mpks[0]
            # Build names contain no underscores, so the rest of the name after the model ID is the build.
            build = mpk.name.removesuffix("_mpk.tar.gz").removeprefix("yolo11m_obb_")
            if mpk.name.startswith("yolo11m_obb_") and build and "_" not in build and mpk.is_file():
                return mpk

        found = ", ".join(path.name for path in mpks) or "none"
        raise ValueError(f"expected one yolo11m_obb_<build>_mpk.tar.gz in {model_package_dir}, found {found}")


@dataclass(frozen=True, eq=False)
class OrientedDetections:
    """Rotated boxes in one image, grouped by class in ascending class index, best score first within a class.
    Every array is owned and read-only.

    Attributes:
        boxes: float64 (N, 5) centre x, centre y, width, height in image pixels, then the angle in radians. Boxes
            are not clipped to the image.
        corners: float64 (N, 4, 2) the x, y image-pixel corners of each box, in Ultralytics' xyxyxyxy order.
        scores: float64 (N,) class confidence from 0 to 1.
        class_ids: int64 (N,) zero-based index into CLASSES, the DOTA-v1.0 class names.
    """

    boxes: np.ndarray
    corners: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray


def _validate_image(image: np.ndarray) -> None:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
        raise ValueError(f"expected a non-empty HWC uint8 RGB image, got {image.dtype} {image.shape}")


def _covariance(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a, b, c of each box's Gaussian covariance [[a, c], [c, b]], as Ultralytics' probiou models a box."""
    a, b = boxes[:, 2] ** 2 / 12, boxes[:, 3] ** 2 / 12
    cos, sin = np.cos(boxes[:, 4]), np.sin(boxes[:, 4])
    return a * cos**2 + b * sin**2, a * sin**2 + b * cos**2, (a - b) * cos * sin


def _probiou(first: np.ndarray, second: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Ultralytics' batch_probiou between xywhr boxes: one minus the Hellinger distance of their Gaussians."""
    x1, y1 = first[:, :1], first[:, 1:2]
    x2, y2 = second[:, 0], second[:, 1]
    a1, b1, c1 = (value[:, None] for value in _covariance(first))
    a2, b2, c2 = _covariance(second)
    a, b, c = a1 + a2, b1 + b2, c1 + c2
    t1 = (a * (y1 - y2) ** 2 + b * (x1 - x2) ** 2) / (a * b - c**2 + eps) * 0.25
    t2 = (c * (x2 - x1) * (y1 - y2)) / (a * b - c**2 + eps) * 0.5
    spread = np.sqrt(np.clip(a1 * b1 - c1**2, 0, None) * np.clip(a2 * b2 - c2**2, 0, None))
    t3 = np.log((a * b - c**2) / (4 * spread + eps) + eps) * 0.5
    distance = np.clip(t1 + t2 + t3, eps, 100.0)
    return 1 - np.sqrt(1 - np.exp(-distance) + eps)


def _owned(values: np.ndarray, dtype: type) -> np.ndarray:
    array = np.array(values, dtype=dtype, order="C", copy=True)
    array.setflags(write=False)
    return array


def _read_rgb(path: Path) -> np.ndarray:
    # DOTA annotations ignore EXIF orientation, so the boxes match the stored pixel grid.
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="one image file")
    args = parser.parse_args(argv)

    try:
        model = Yolo11mObb(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    image = _read_rgb(args.input)

    with model:
        detections = model.infer(image)

    shown = np.flatnonzero(detections.scores >= DISPLAY_SCORE)
    for index in shown[np.argsort(-detections.scores[shown], kind="stable")]:
        x, y, width, height, angle = detections.boxes[index]
        corners = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy in detections.corners[index])
        name = CLASSES[detections.class_ids[index]]
        print(
            f"class={name} score={detections.scores[index]:.3f} "
            f"box=[{x:.1f}, {y:.1f}, {width:.1f}, {height:.1f}, {angle:.3f}] corners={corners}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
