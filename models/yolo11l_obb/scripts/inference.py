"""Find objects as rotated boxes in one aerial image with YOLO11l-obb on a Modalix DevKit.

Activate the PyNeat environment and unzip the model package into obb/. Then run

    python inference.py --model-package-dir obb --input aerial.jpg

Each line lists a detection scoring at least 0.25: its DOTA class name, score, rotated box as centre x, centre y,
width, height in image pixels and angle in radians, and its four corners.

The image is cut into overlapping 1024x1024 windows. OpenCV letterboxes each window on the CPU, the MPK runs the
network, and NumPy decodes each window's head outputs with Ultralytics' validation NMS and merges the windows'
detections.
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

# The FP32 baseline decodes and merges windows on hosts without PyNeat.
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
STRIDES = (8, 16, 32)
# Each box side is a distribution over DFL_BINS distances (in grid cells). The box uses its expected value.
DFL_BINS = 16
# The MPK returns bbox_0..2 (DFL logits, side-major: left, top, right, bottom, 16 bins each), class_logit_0..2
# then angle_0..2 (raw logits) in NHWC. Anchors are the grid-cell centres of each level, row-major from stride 8
# to stride 32, as Ultralytics' make_anchors lays them out.
GRIDS = [IMAGE_SIZE // stride for stride in STRIDES]
OUTPUT_SHAPES = [(1, size, size, channels) for channels in (4 * DFL_BINS, len(CLASSES), 1) for size in GRIDS]
ANCHORS = np.concatenate(
    [np.stack(np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5), axis=-1).reshape(-1, 2) for size in GRIDS]
)
ANCHOR_STRIDES = np.repeat(STRIDES, [size * size for size in GRIDS])[:, None]
# The CLI prints only confident detections. infer() returns every kept detection, as DOTA scoring needs.
DISPLAY_SCORE = 0.25


class Yolo11lObb:
    """Runs YOLO11l-obb rotated-box detection on whole aerial images on a Modalix DevKit.

    infer() takes a whole image and returns merged detections. tile_windows(), window_tensor() and decode_window()
    expose the steps it runs for each window.

    Attributes:
        model: pyneat.Model of the compiled network. It takes one letterboxed 1024x1024 float32 window from
            window_tensor() and returns the raw head outputs, which decode_window() turns into rotated boxes.
    """

    # Ultralytics' OBB validation NMS settings: every anchor/class pair scoring above 0.01 (multi-label), at most
    # 30000 of them by score, class-aware Fast-NMS on probabilistic IoU at 0.7, then the best 300.
    SCORE_THRESHOLD = 0.01
    MAX_NMS = 30_000
    NMS_IOU = 0.7
    MAX_DET = 300
    # The decoder skips logits at or below this floor. They can never reach SCORE_THRESHOLD:
    LOGIT_FLOOR = -4.6  # sigmoid(-4.6) is about 0.00995.
    # Ultralytics merges the windows of an image with Fast-NMS on probabilistic IoU at 0.3, one class at a time.
    MERGE_IOU = 0.3
    # Fast-NMS compares at most this many boxes at a time against every higher-scoring box, to bound memory.
    MERGE_BLOCK = 256

    def __init__(self, model_package_dir: str | Path) -> None:
        """Loads the model package. The runner is built on the first infer() call.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
        """
        mpk = self._find_mpk(Path(model_package_dir))

        self.model = pyneat.Model(str(mpk))
        self._runner: Any | None = None

    def __enter__(self) -> Yolo11lObb:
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
            x0, y0, x1, y1 = window
            tensor = self.window_tensor(image_rgb[y0:y1, x0:x1])
            outputs = self._run(tensor, timeout_ms)
            window_detections.append(self.decode_window(outputs, window, width, height))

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
    def window_tensor(window_rgb: np.ndarray) -> Any:
        """Letterbox one RGB window to 1024x1024 and scale it to [0, 1], as calibration.preprocess_tile does."""
        _validate_image(window_rgb)

        letterboxed = _letterbox(window_rgb).astype(np.float32) / np.float32(255)
        return pyneat.Tensor.from_numpy(np.ascontiguousarray(letterboxed), copy=True)

    @classmethod
    def decode_window(
        cls, outputs: list[np.ndarray], window: tuple[int, int, int, int], width: int, height: int
    ) -> np.ndarray:
        """Decode one window's head outputs into rows [x, y, w, h, angle, score, class] in image pixels.

        Decodes the raw heads as the Ultralytics OBB head does, then applies Ultralytics' validation NMS. Only the
        anchors with a class logit above LOGIT_FLOOR are decoded, which leaves the result unchanged.
        """
        shapes = [output.shape for output in outputs]
        if shapes != OUTPUT_SHAPES:
            raise ValueError(f"unexpected MPK outputs: {shapes}")

        box_logits = np.concatenate([output.reshape(-1, 4 * DFL_BINS) for output in outputs[:3]])
        logits = np.concatenate([output.reshape(-1, len(CLASSES)) for output in outputs[3:6]])
        angle_logits = np.concatenate([output.reshape(-1) for output in outputs[6:]])
        # A NaN or +inf logit reaches its anchor's maximum. A -inf one scores 0 and is never kept.
        finite_logits = np.isfinite(logits.max(axis=1)).all()
        if not (np.isfinite(box_logits).all() and finite_logits and np.isfinite(angle_logits).all()):
            raise ValueError("MPK output contains non-finite values")

        # Multi-label candidates in anchor-then-class order, as torch.where returns them.
        anchor, label = np.nonzero(logits > cls.LOGIT_FLOOR)
        scores = _sigmoid(logits[anchor, label])
        passed = scores > cls.SCORE_THRESHOLD
        anchor, label, scores = anchor[passed], label[passed], scores[passed]
        if len(scores) > cls.MAX_NMS:
            capped = np.argsort(-scores, kind="stable")[: cls.MAX_NMS]
            anchor, label, scores = anchor[capped], label[capped], scores[capped]

        # Ultralytics' dist2rbox: left and top then right and bottom distances in the box's own frame, in grid
        # cells. The centre is half their difference from the anchor, rotated by the angle
        # (sigmoid(logit) - 0.25) * pi.
        distances = _side_distances(box_logits[anchor])
        near, far = distances[:, :2], distances[:, 2:]
        angle = (_sigmoid(angle_logits[anchor].astype(np.float64)) - 0.25) * np.pi
        cos, sin = np.cos(angle), np.sin(angle)
        shift_x, shift_y = ((far - near) / 2).T
        centres = ANCHORS[anchor] + np.stack([shift_x * cos - shift_y * sin, shift_x * sin + shift_y * cos], axis=1)
        strides = ANCHOR_STRIDES[anchor]
        boxes = np.column_stack([centres * strides, (near + far) * strides, angle])

        # Highest score first. Equal scores keep their candidate order, as a stable sort over all candidates would.
        kept = np.sort(cls._class_nms(boxes, scores, label, cls.NMS_IOU))
        kept = kept[np.argsort(-scores[kept], kind="stable")][: cls.MAX_DET]
        detections = np.column_stack([boxes[kept], scores[kept], label[kept]])

        # Undo the letterbox of the window's crop, which ends at the image edge, and add the window's offset, as
        # Ultralytics' validator and DOTA merge do. Neither clips a rotated box.
        x0, y0, x1, y1 = window
        crop_width, crop_height = min(x1, width) - x0, min(y1, height) - y0
        gain, _, (left, top, _, _) = _letterbox_geometry(crop_width, crop_height)
        detections[:, :2] = (detections[:, :2] - [left, top]) / gain + [x0, y0]
        detections[:, 2:4] /= gain

        return detections

    @classmethod
    def merge(cls, detections: np.ndarray) -> np.ndarray:
        """Merge an image's window detections class by class, as Ultralytics' DOTA merge does with a class offset."""
        return detections[cls._class_nms(detections[:, :5], detections[:, 5], detections[:, 6], cls.MERGE_IOU)]

    @staticmethod
    def corners(boxes: np.ndarray) -> np.ndarray:
        """Ultralytics' xywhr2xyxyxyxy: the four corners of each rotated box, shape (n, 4, 2)."""
        cos, sin = np.cos(boxes[:, 4]), np.sin(boxes[:, 4])
        along = np.stack([boxes[:, 2] / 2 * cos, boxes[:, 2] / 2 * sin], axis=1)[:, None]
        across = np.stack([-boxes[:, 3] / 2 * sin, boxes[:, 3] / 2 * cos], axis=1)[:, None]
        signs_along = np.array([1, 1, -1, -1])[None, :, None]
        signs_across = np.array([1, -1, -1, 1])[None, :, None]
        return boxes[:, None, :2] + signs_along * along + signs_across * across

    def _run(self, tensor: Any, timeout_ms: int) -> list[np.ndarray]:
        """Run one window on the cached runner, building it on the first window."""
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except Exception:
            # A failed or timed-out run can leave its window in the runner, so the next call builds a fresh one.
            self.close()
            raise

        return [output.to_numpy(copy=False) for output in outputs]

    @classmethod
    def _class_nms(cls, boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, threshold: float) -> np.ndarray:
        """Return the indices Fast-NMS keeps within each class, in ascending class order, best score first.

        Ultralytics offsets each class by 7680 px so one Fast-NMS never suppresses across classes. probiou between
        boxes that far apart is about 0, so running Fast-NMS one class at a time keeps the same boxes.
        """
        kept = [np.zeros(0, dtype=np.int64)]
        for label in np.unique(labels):
            members = np.flatnonzero(labels == label)
            kept.append(members[cls._fast_nms(boxes[members], scores[members], threshold)])

        return np.concatenate(kept)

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
        """Find the single YOLO11l-obb archive in the extracted package."""
        if not model_package_dir.is_dir():
            hint = ". Unzip the downloaded package first" if model_package_dir.suffix.lower() == ".zip" else ""
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}{hint}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) == 1:
            mpk = mpks[0]
            # Build names contain no underscores, so the rest of the name after the model ID is the build.
            build = mpk.name.removesuffix("_mpk.tar.gz").removeprefix("yolo11l_obb_")
            if mpk.name.startswith("yolo11l_obb_") and build and "_" not in build and mpk.is_file():
                return mpk

        found = ", ".join(path.name for path in mpks) or "none"
        raise ValueError(f"expected one yolo11l_obb_<build>_mpk.tar.gz in {model_package_dir}, found {found}")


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


def _letterbox_geometry(width: int, height: int) -> tuple[float, tuple[int, int], tuple[int, int, int, int]]:
    """Return Ultralytics' LetterBox gain, resized (width, height) and (left, top, right, bottom) padding."""
    gain = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    resized = (round(width * gain), round(height * gain))
    pad_x, pad_y = (IMAGE_SIZE - resized[0]) / 2, (IMAGE_SIZE - resized[1]) / 2
    # The 0.1 offsets put an odd padding pixel on the right or bottom, as Ultralytics does.
    return gain, resized, (round(pad_x - 0.1), round(pad_y - 0.1), round(pad_x + 0.1), round(pad_y + 0.1))


def _letterbox(image: np.ndarray) -> np.ndarray:
    """Scale an RGB image to fit IMAGE_SIZE, up or down, and pad it to a centered square, as calibration.py does."""
    height, width = image.shape[:2]
    _, resized, (left, top, right, bottom) = _letterbox_geometry(width, height)
    if resized != (width, height):
        image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)

    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(FILL, FILL, FILL))


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))


def _side_distances(logits: np.ndarray) -> np.ndarray:
    """Ultralytics' DFL: the expected distance of each box side under the softmax over its DFL_BINS logits."""
    logits = logits.reshape(-1, 4, DFL_BINS).astype(np.float64)
    weights = np.exp(logits - logits.max(axis=2, keepdims=True))
    return (weights @ np.arange(DFL_BINS)) / weights.sum(axis=2)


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
        model = Yolo11lObb(args.model_package_dir)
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
