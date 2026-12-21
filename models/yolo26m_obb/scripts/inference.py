"""Detect rotated DOTA objects in one aerial image with YOLO26m-obb on a Modalix DevKit.

See docs/getting-started.md for setup and package commands.
"""

# Copied from models/yolo26n_obb/scripts/inference.py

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


class Yolo26mObb:
    """YOLO26m-obb rotated-box detector on a Modalix DevKit."""

    INPUT_SIZE = IMAGE_SIZE
    # Ultralytics' end-to-end selection and oriented-box validation settings: the best 300 anchor/class pairs
    # scoring above 0.01, the confidence its validator sets for the obb task.
    TOP_K = 300
    SCORE_THRESHOLD = 0.01

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_frame_width: int = 1280,
        max_frame_height: int = 720,
    ) -> None:
        if max_frame_width < 1 or max_frame_height < 1:
            raise ValueError(f"max frame size must be positive, got {max_frame_width}x{max_frame_height}")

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

        # YoloV26Obb takes no NMS threshold. The end-to-end head is trained to give one box per object.
        options.decode_type = pyneat.BoxDecodeType.YoloV26Obb
        options.top_k = self.TOP_K
        options.score_threshold = self.SCORE_THRESHOLD

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> Yolo26mObb:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, frame_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> OrientedDetections:
        """Run one HWC uint8 RGB frame and return rotated boxes (N, 5) and corners (N, 4, 2) in frame pixels."""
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
        except BaseException:
            # A failed or interrupted run can leave its frame in the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self.detections(outputs, width=width, height=height)

    def frame_tensor(self, frame_rgb: np.ndarray) -> Any:
        if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or frame_rgb.dtype != np.uint8 or not frame_rgb.size:
            raise ValueError(f"expected a non-empty HWC uint8 RGB image, got {frame_rgb.dtype} {frame_rgb.shape}")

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
        decoded = pyneat.decode_obb(outputs)
        if len(decoded) != 1:
            raise RuntimeError(f"expected one oriented-box tensor, got {len(decoded)}")

        fields = (decoded[0].geometry, decoded[0].scores, decoded[0].class_ids)
        geometry, scores, class_ids = (field.to_numpy(copy=False) for field in fields)
        if not (np.isfinite(geometry).all() and np.isfinite(scores).all()):
            raise RuntimeError("YOLO26m-obb returned non-finite detections")
        if ((class_ids < 0) | (class_ids >= len(CLASSES))).any():
            raise RuntimeError("YOLO26m-obb returned an invalid class index")

        boxes = np.array(geometry, dtype=np.float64, order="C", copy=True)
        if (
            self.uses_cpu_letterbox
            and width is not None
            and height is not None
            and (width, height) != (self.INPUT_SIZE, self.INPUT_SIZE)
        ):
            gain, _, (left, top, _, _) = _letterbox_geometry(width, height, self.INPUT_SIZE)
            boxes[:, 0] = (boxes[:, 0] - left) / gain
            boxes[:, 1] = (boxes[:, 1] - top) / gain
            boxes[:, 2:4] /= gain

        return OrientedDetections(
            boxes=boxes,
            corners=self.corners(boxes),
            scores=np.array(scores, dtype=np.float64, order="C", copy=True),
            class_ids=np.array(class_ids, dtype=np.int64, order="C", copy=True),
        )

    @staticmethod
    def corners(boxes: np.ndarray) -> np.ndarray:
        """Return the four corners of each rotated box in Ultralytics xyxyxyxy order, shape (N, 4, 2)."""
        cos, sin = np.cos(boxes[:, 4]), np.sin(boxes[:, 4])
        along = np.stack([boxes[:, 2] / 2 * cos, boxes[:, 2] / 2 * sin], axis=1)[:, None]
        across = np.stack([-boxes[:, 3] / 2 * sin, boxes[:, 3] / 2 * cos], axis=1)[:, None]
        signs_along = np.array([1, 1, -1, -1])[None, :, None]
        signs_across = np.array([1, -1, -1, 1])[None, :, None]
        return boxes[:, None, :2] + signs_along * along + signs_across * across

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks = sorted(path for path in model_package_dir.glob("*_mpk.tar.gz") if path.is_file())
        if len(mpks) != 1:
            found = ", ".join(path.name for path in mpks) or "none"
            raise ValueError(f"expected one *_mpk.tar.gz in {model_package_dir}, found {found}")

        return mpks[0]


@dataclass(frozen=True, eq=False)
class OrientedDetections:
    """Rotated boxes (N, 5) [cx, cy, w, h, angle], corners (N, 4, 2) in image pixels, scores, and CLASSES indices."""

    boxes: np.ndarray
    corners: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray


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


def _even_scale(image: np.ndarray) -> np.ndarray:
    # Neat decodes rotated boxes only when both sides scale alike. Padding right or bottom preserves coordinates.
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
    parser.add_argument("--input", type=Path, required=True, help="aerial image file")
    args = parser.parse_args(argv)

    # DOTA annotations ignore EXIF orientation, so the boxes match the stored pixel grid.
    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise SystemExit(f"could not read image: {args.input}")

    image = _even_scale(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    height, width = image.shape[:2]

    try:
        model = Yolo26mObb(args.model_package_dir, max_frame_width=width, max_frame_height=height)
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
