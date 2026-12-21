"""Segment objects in one image with YOLOv8l-seg on a Modalix DevKit.

Activate the PyNeat environment and unzip the model package into seg/. Then run

    python inference.py --model-package-dir seg --input frame.jpg

Each line lists a detection scoring at least 0.25: the zero-based class index, the score, the box corners in image
pixels and the number of mask pixels.
"""

# Copied from models/yolov8n_seg/scripts/inference.py

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# The host baseline restores masks with this class without loading a DevKit model.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None

# The CLI prints only confident detections. infer() returns every kept detection, as COCO scoring needs.
DISPLAY_SCORE = 0.25


class Yolov8lSeg:
    """Runs YOLOv8l-seg instance segmentation on a Modalix DevKit.

    Attributes:
        model: Configured pyneat.Model with Neat letterbox preprocessing and YoloV8Seg box decode.
    """

    NUM_CLASSES = 80
    IMAGE_SIZE = 640
    # The decoder's masks cover the letterboxed 640x640 input at a quarter of its resolution.
    MASK_SIZE = 160
    # Ultralytics' COCO validation limits: up to 300 detections scoring at least 0.001, NMS at IoU 0.7.
    TOP_K = 300
    SCORE_THRESHOLD = 0.001
    NMS_IOU_THRESHOLD = 0.7

    def __init__(
        self, model_package_dir: str | Path, *, max_frame_width: int = 1280, max_frame_height: int = 720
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

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = max_frame_width
        options.preprocess.input_max_height = max_frame_height
        options.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        # The default mean 0 and stddev 1, marked explicit, turn normalization on: pixels / 255.
        options.preprocess.normalize.has_explicit_stats = True

        options.decode_type = pyneat.BoxDecodeType.YoloV8Seg
        options.top_k = self.TOP_K
        options.score_threshold = self.SCORE_THRESHOLD
        options.nms_iou_threshold = self.NMS_IOU_THRESHOLD

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> Yolov8lSeg:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the runner and keep the configured model available for benchmarking."""
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, frame_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> Segmentations:
        """Runs one synchronous pass on an RGB frame.

        Args:
            frame_rgb: HWC uint8 RGB image no larger than the configured frame capacity.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            The detections and their masks in frame pixels, best score first.
        """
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
            # A failed or timed-out run can leave the runner unusable, so the next call builds a new one.
            self.close()
            raise

        boxes, input_masks = self.detections(outputs, width, height)
        masks = self.restore_masks(boxes, input_masks, width, height)

        return Segmentations(boxes, masks)

    @staticmethod
    def frame_tensor(frame_rgb: np.ndarray) -> Any:
        """Copy the RGB frame into the tensor that inference and both benchmarks take."""
        # A cast would turn a float frame scaled to [0, 1] into a black one, so only uint8 RGB is accepted.
        if frame_rgb.dtype != np.uint8 or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or 0 in frame_rgb.shape:
            raise ValueError(f"expected an HxWx3 uint8 RGB frame, got {frame_rgb.dtype} {list(frame_rgb.shape)}")

        # PyNeat rejects a read-only frame and a zero stride, and np.ascontiguousarray keeps both.
        if not frame_rgb.flags.writeable or frame_rgb.strides != (frame_rgb.shape[1] * 3, 3, 1):
            frame_rgb = frame_rgb.copy(order="C")
        return pyneat.Tensor.from_numpy(
            frame_rgb,
            copy=True,
            image_format=pyneat.PixelFormat.RGB,
        )

    @classmethod
    def detections(cls, outputs: list[Any], width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        """Read Neat's native BoxDecode result into owned arrays.

        Returns:
            The boxes of Segmentations for a width x height frame, and one uint8 160x160 mask per box. A mask
            covers the letterboxed input, holds 255 times the mask probability and is zero outside the box.
        """
        # Rounding a box can move its far corner one pixel past the frame.
        decoded = pyneat.decode_segmentation(outputs, clamp_to=(width, height), strict=True)
        if len(decoded) != 1:
            raise RuntimeError(f"expected one segmentation result, got {len(decoded)}")

        boxes = decoded[0].boxes.to_numpy(copy=True)
        input_masks = decoded[0].masks.to_numpy(copy=True)
        if boxes.ndim != 2 or boxes.shape[1] != 6 or input_masks.shape != (len(boxes), cls.MASK_SIZE, cls.MASK_SIZE):
            raise RuntimeError(
                f"expected [N, 6] boxes with [N, 160, 160] masks, got {boxes.shape}, {input_masks.shape}"
            )

        if not np.isfinite(boxes).all():
            raise RuntimeError("YOLOv8l-seg returned non-finite detections")

        labels = boxes[:, 5]
        if ((labels < 0) | (labels >= cls.NUM_CLASSES) | (labels != np.floor(labels))).any():
            raise RuntimeError("YOLOv8l-seg returned an invalid class index")

        return boxes, input_masks

    @classmethod
    def restore_masks(
        cls, boxes: np.ndarray, input_masks: np.ndarray, width: int, height: int
    ) -> tuple[np.ndarray, ...]:
        """Undo the letterbox: resample each 160x160 mask at the frame pixels its box covers, then threshold it."""
        # Neat rounds the short side up and puts an odd padding pixel on the right or bottom.
        longest_side = max(width, height)
        resized_width = math.ceil(width * cls.IMAGE_SIZE / longest_side)
        resized_height = math.ceil(height * cls.IMAGE_SIZE / longest_side)
        left = (cls.IMAGE_SIZE - resized_width) // 2
        top = (cls.IMAGE_SIZE - resized_height) // 2

        # Mask cells per frame pixel, and the mask position of the center of the frame's first pixel.
        cell = cls.IMAGE_SIZE / cls.MASK_SIZE
        step_x, step_y = resized_width / width / cell, resized_height / height / cell
        first_x, first_y = left / cell + step_x / 2 - 0.5, top / cell + step_y / 2 - 0.5

        masks = []
        for (x1, y1, x2, y2), input_mask in zip(boxes[:, :4].astype(int), input_masks, strict=True):
            mask = np.zeros((y2 - y1, x2 - x1), bool)
            # A sliver at the frame's edge can round to an empty box, which OpenCV cannot resample.
            if mask.size:
                frame_to_mask = np.array([[step_x, 0, first_x + x1 * step_x], [0, step_y, first_y + y1 * step_y]])
                probabilities = cv2.warpAffine(
                    input_mask,
                    frame_to_mask,
                    (mask.shape[1], mask.shape[0]),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                mask = probabilities > 127  # Half of 255.
            masks.append(mask)

        return tuple(masks)

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        """Find the single YOLOv8l-seg archive in the extracted package."""
        if not model_package_dir.is_dir():
            hint = ". Unzip the downloaded package first" if model_package_dir.suffix.lower() == ".zip" else ""
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}{hint}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) == 1:
            mpk = mpks[0]
            # Build names contain no underscores, so the last separator ends the model ID.
            model_id, _, build = mpk.name.removesuffix("_mpk.tar.gz").rpartition("_")
            if model_id == "yolov8l_seg" and build and mpk.is_file():
                return mpk

        found = ", ".join(path.name for path in mpks) or "none"
        raise ValueError(f"expected one yolov8l_seg_<build>_mpk.tar.gz in {model_package_dir}, found {found}")


@dataclass(frozen=True, eq=False)
class Segmentations:
    """Detections in one frame, best score first, in owned arrays.

    Attributes:
        boxes: float32 (N, 6) rows [x1, y1, x2, y2, score, class_id]. Corners are whole frame pixels inside the
            frame. Class IDs are zero-based indices in COCO category order.
        masks: One bool array per box, in the same order, covering frame rows y1:y2 and columns x1:x2. Pixels
            outside the box are unset.
    """

    boxes: np.ndarray
    masks: tuple[np.ndarray, ...]


def _read_rgb(path: Path) -> np.ndarray:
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

    image = _read_rgb(args.input)
    height, width = image.shape[:2]

    try:
        model = Yolov8lSeg(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        segmentations = model.infer(image)

    for (x1, y1, x2, y2, score, class_id), mask in zip(segmentations.boxes, segmentations.masks, strict=True):
        if score >= DISPLAY_SCORE:
            print(
                f"class={int(class_id)} score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}] "
                f"mask_pixels={mask.sum()}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
