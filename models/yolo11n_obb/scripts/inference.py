"""Find objects as rotated boxes in one aerial image with YOLO11n-obb on a Modalix DevKit.

Activate the PyNeat environment and unzip the model package into obb/. Then run

    python inference.py --model-package-dir obb --input aerial.jpg

Each line lists a detection scoring at least 0.25: its DOTA class name, score, rotated box as centre x, centre y,
width, height in image pixels and angle in radians, and its four corners.

The script letterboxes the whole image to 1024x1024 (through Neat on INT8 builds and on the CPU before Neat
normalization on BF16 builds), runs the network and decodes its rotated boxes. Small objects in a much larger image
shrink with it. For those, cut the image into overlapping windows as accuracy.py does.
"""

# Copied from models/yolov8n_obb/scripts/inference.py

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# The FP32 baseline reads the decoder settings and corner order on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None

IMAGE_SIZE = 1024
FILL = 114
# DOTA-v1.0 classes in the checkpoint's class order, spelled as in the label files.
CLASSES = (
    "plane ship storage-tank baseball-diamond tennis-court basketball-court ground-track-field harbor "
    "bridge large-vehicle small-vehicle helicopter roundabout soccer-ball-field swimming-pool"
).split()
# The CLI prints only confident detections. infer() returns every kept detection, as DOTA scoring needs.
DISPLAY_SCORE = 0.25


class Yolo11nObb:
    """Runs YOLO11n-obb rotated-box detection on aerial images on a Modalix DevKit.

    infer() runs one frame through preprocessing, the network and Neat's box decode.

    Attributes:
        model: Configured pyneat.Model with Neat preprocessing and YoloV8Obb box decode, which YOLO11 shares with
            YOLOv8. It takes one RGB frame from frame_tensor().
        uses_cpu_letterbox: Whether this build letterboxes frames on the CPU before Neat normalization.
    """

    INPUT_SIZE = IMAGE_SIZE
    # Ultralytics' OBB validation settings, which keep the low scores that DOTA's precision-recall curves need. The
    # decoder scores only the best class of each cell, then runs class-wise Fast-NMS on probabilistic IoU.
    SCORE_THRESHOLD = 0.01
    NMS_IOU = 0.7
    TOP_K = 300

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_frame_width: int = 1280,
        max_frame_height: int = 720,
    ) -> None:
        """Loads the model package and configures Neat preprocessing and box decode.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
            max_frame_width: Widest RGB frame, in pixels, that infer() accepts.
            max_frame_height: Tallest RGB frame, in pixels, that infer() accepts.
        """
        for name, value in (("max_frame_width", max_frame_width), ("max_frame_height", max_frame_height)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

        mpk = self._find_mpk(Path(model_package_dir))

        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height

        probe = pyneat.Model(str(mpk))
        self.uses_cpu_letterbox = probe.preprocess_requirements().output_dtype == "EVXX_BFLOAT16"
        del probe

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = self.INPUT_SIZE if self.uses_cpu_letterbox else max_frame_width
        options.preprocess.input_max_height = self.INPUT_SIZE if self.uses_cpu_letterbox else max_frame_height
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

    def __enter__(self) -> Yolo11nObb:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the runner and keep the configured model available for benchmarking."""
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, frame_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> OrientedDetections:
        """Runs one synchronous detection pass on an RGB frame, letterboxing it and decoding its rotated boxes.

        Args:
            frame_rgb: HWC uint8 RGB image no larger than the configured frame capacity. On INT8 builds, Neat decodes
                rotated boxes only when its letterbox scales both sides alike, so pad a frame such as 1366x768 to a
                square first.
            timeout_ms: Inference timeout in milliseconds.

        Returns:
            The objects in the frame, in frame pixels and in Neat's order.
        """
        if timeout_ms <= 0:
            raise ValueError(f"timeout_ms must be positive, got {timeout_ms}")

        tensor = self.frame_tensor(frame_rgb)
        # Neat sizes its preprocessing buffers to the frame capacity set in the constructor.
        height, width = frame_rgb.shape[:2]
        if width > self.max_frame_width or height > self.max_frame_height:
            raise ValueError(
                f"frame {width}x{height} exceeds the configured {self.max_frame_width}x{self.max_frame_height}"
            )

        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except Exception:
            # A failed or timed-out run can leave its frame in the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self.detections(outputs, width=width, height=height)

    def frame_tensor(self, frame_rgb: np.ndarray) -> Any:
        """Copy the RGB frame into the tensor that inference and the benchmark both take.

        On BF16 builds, frames not already 1024x1024 are letterboxed on the CPU before Neat normalizes them.
        """
        _validate_image(frame_rgb)
        if self.uses_cpu_letterbox and frame_rgb.shape[:2] != (self.INPUT_SIZE, self.INPUT_SIZE):
            frame_rgb = _letterbox(frame_rgb, self.INPUT_SIZE)

        # PyNeat rejects a read-only frame and a zero stride, and np.ascontiguousarray keeps both.
        if not frame_rgb.flags.writeable or frame_rgb.strides != (frame_rgb.shape[1] * 3, 3, 1):
            frame_rgb = frame_rgb.copy(order="C")

        return pyneat.Tensor.from_numpy(frame_rgb, copy=True, image_format=pyneat.PixelFormat.RGB)

    def detections(
        self,
        outputs: list[Any],
        width: int | None = None,
        height: int | None = None,
    ) -> OrientedDetections:
        """Read Neat's native box decode result into owned arrays, mapping canvas boxes back to image pixels on BF16."""
        decoded = pyneat.decode_obb(outputs)
        if len(decoded) != 1:
            raise RuntimeError(f"expected one oriented-box tensor, got {len(decoded)}")

        fields = (decoded[0].geometry, decoded[0].scores, decoded[0].class_ids)
        geometry, scores, class_ids = (field.to_numpy(copy=False) for field in fields)
        if not (np.isfinite(geometry).all() and np.isfinite(scores).all()):
            raise RuntimeError("YOLO11n-obb returned non-finite detections")
        if ((class_ids < 0) | (class_ids >= len(CLASSES))).any():
            raise RuntimeError("YOLO11n-obb returned an invalid class index")

        if (
            self.uses_cpu_letterbox
            and width is not None
            and height is not None
            and (width, height) != (self.INPUT_SIZE, self.INPUT_SIZE)
        ):
            gain, _, (left, top, _, _) = _letterbox_geometry(width, height, self.INPUT_SIZE)
            geometry = np.array(geometry, dtype=np.float64, copy=True)
            geometry[:, 0] = (geometry[:, 0] - left) / gain
            geometry[:, 1] = (geometry[:, 1] - top) / gain
            geometry[:, 2:4] /= gain

        return self._oriented_detections(geometry, scores, class_ids)

    @staticmethod
    def corners(boxes: np.ndarray) -> np.ndarray:
        """Ultralytics' xywhr2xyxyxyxy: the four corners of each rotated box, shape (n, 4, 2)."""
        cos, sin = np.cos(boxes[:, 4]), np.sin(boxes[:, 4])
        along = np.stack([boxes[:, 2] / 2 * cos, boxes[:, 2] / 2 * sin], axis=1)[:, None]
        across = np.stack([-boxes[:, 3] / 2 * sin, boxes[:, 3] / 2 * cos], axis=1)[:, None]
        signs_along = np.array([1, 1, -1, -1])[None, :, None]
        signs_across = np.array([1, -1, -1, 1])[None, :, None]
        return boxes[:, None, :2] + signs_along * along + signs_across * across

    @classmethod
    def _oriented_detections(cls, boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray) -> OrientedDetections:
        boxes = _owned(boxes, np.float64)

        return OrientedDetections(
            boxes=boxes,
            corners=_owned(cls.corners(boxes), np.float64),
            scores=_owned(scores, np.float64),
            class_ids=_owned(class_ids, np.int64),
        )

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        """Find the single YOLO11n-obb archive in the extracted package."""
        if not model_package_dir.is_dir():
            hint = ". Unzip the downloaded package first" if model_package_dir.suffix.lower() == ".zip" else ""
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}{hint}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) == 1:
            mpk = mpks[0]
            # Build names contain no underscores, so the rest of the name after the model ID is the build.
            build = mpk.name.removesuffix("_mpk.tar.gz").removeprefix("yolo11n_obb_")
            if mpk.name.startswith("yolo11n_obb_") and build and "_" not in build and mpk.is_file():
                return mpk

        found = ", ".join(path.name for path in mpks) or "none"
        raise ValueError(f"expected one yolo11n_obb_<build>_mpk.tar.gz in {model_package_dir}, found {found}")


@dataclass(frozen=True, eq=False)
class OrientedDetections:
    """Rotated boxes in one image. Every array is owned and read-only.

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


def _letterbox_geometry(width: int, height: int, size: int) -> tuple[float, tuple[int, int], tuple[int, int, int, int]]:
    gain = min(size / height, size / width)
    resized = (max(1, round(width * gain)), max(1, round(height * gain)))
    pad_x, pad_y = (size - resized[0]) / 2, (size - resized[1]) / 2
    # The 0.1 offsets put an odd padding pixel on the right or bottom, as Ultralytics does.
    padding = (round(pad_x - 0.1), round(pad_y - 0.1), round(pad_x + 0.1), round(pad_y + 0.1))
    return gain, resized, padding


def _letterbox(image: np.ndarray, size: int) -> np.ndarray:
    height, width = image.shape[:2]
    _, resized, (left, top, right, bottom) = _letterbox_geometry(width, height, size)
    if resized != (width, height):
        image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(FILL, FILL, FILL))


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


def _even_scale(image: np.ndarray) -> np.ndarray:
    """Pad an image with gray to a square when the letterbox would round its shorter side.

    Neat decodes rotated boxes only when both sides have the same scale. The padding goes on the right or bottom, so
    the boxes stay in image pixels.
    """
    height, width = image.shape[:2]
    side = max(height, width)
    if min(height, width) * IMAGE_SIZE % side == 0:
        return image

    return cv2.copyMakeBorder(image, 0, side - height, 0, side - width, cv2.BORDER_CONSTANT, value=(FILL, FILL, FILL))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="one image file")
    args = parser.parse_args(argv)

    image = _even_scale(_read_rgb(args.input))
    height, width = image.shape[:2]

    try:
        model = Yolo11nObb(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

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
