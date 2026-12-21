"""Detect objects in one image with YOLOv8l on a Modalix DevKit.

Activate the PyNeat environment and unzip the model package into yolo/. Then run

    python inference.py --model-package-dir yolo --input frame.jpg

Each detection lists the zero-based class index, confidence score and box corners in image pixels.
"""

# Copied from models/yolo26n/scripts/inference.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# The host baseline uses the detector defaults without loading a DevKit model.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


class Yolov8l:
    """Runs YOLOv8l object detection on a Modalix DevKit.

    Attributes:
        model: Configured pyneat.Model with Neat letterbox preprocessing and YoloV8 box decode.
        max_frame_width: Widest RGB frame, in pixels, that infer() and both benchmarks accept.
        max_frame_height: Tallest RGB frame, in pixels, that infer() and both benchmarks accept.
        top_k: Maximum detections returned per frame.
        score_threshold: Minimum confidence score kept.
        nms_iou_threshold: Intersection over union above which a lower-scoring box of the same class is dropped.
    """

    NUM_CLASSES = 80
    # Ultralytics' COCO validation limits: up to 300 detections scoring at least 0.001, NMS at IoU 0.7.
    TOP_K = 300
    SCORE_THRESHOLD = 0.001
    NMS_IOU_THRESHOLD = 0.7

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_frame_width: int = 1280,
        max_frame_height: int = 720,
        top_k: int = TOP_K,
        score_threshold: float = SCORE_THRESHOLD,
        nms_iou_threshold: float = NMS_IOU_THRESHOLD,
    ) -> None:
        """Loads the model package and configures Neat preprocessing and box decode.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
            max_frame_width: Widest RGB frame, in pixels, that infer() accepts.
            max_frame_height: Tallest RGB frame, in pixels, that infer() accepts.
            top_k: Maximum detections returned per frame, from 1 to 65,536.
            score_threshold: Minimum confidence score kept, at least 0 and below 1.
            nms_iou_threshold: Same-class overlap that suppresses the lower-scoring box, from 0 to 1.
        """
        for name, value in (("max_frame_width", max_frame_width), ("max_frame_height", max_frame_height)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

        # BoxDecode output capacity, independent of the default detection limit.
        max_top_k = 65_536
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= max_top_k:
            raise ValueError(f"top_k must be an integer from 1 to {max_top_k}, got {top_k!r}")

        if (
            isinstance(score_threshold, bool)
            or not isinstance(score_threshold, (int, float))
            or not 0 <= score_threshold < 1
        ):
            raise ValueError(f"score_threshold must be at least 0 and below 1, got {score_threshold!r}")

        if (
            isinstance(nms_iou_threshold, bool)
            or not isinstance(nms_iou_threshold, (int, float))
            or not 0 <= nms_iou_threshold <= 1
        ):
            raise ValueError(f"nms_iou_threshold must be between 0 and 1, got {nms_iou_threshold!r}")

        mpk = self._find_mpk(Path(model_package_dir))

        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.nms_iou_threshold = nms_iou_threshold

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = max_frame_width
        options.preprocess.input_max_height = max_frame_height
        options.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        # The default mean 0 and stddev 1, marked explicit, turn normalization on: pixels / 255.
        options.preprocess.normalize.has_explicit_stats = True

        options.decode_type = pyneat.BoxDecodeType.YoloV8
        options.top_k = top_k
        options.score_threshold = score_threshold
        options.nms_iou_threshold = nms_iou_threshold

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> Yolov8l:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the runner and keep the configured model available for benchmarking."""
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, frame_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> np.ndarray:
        """Runs one synchronous detection pass on an RGB frame.

        Args:
            frame_rgb: HWC uint8 RGB image no larger than the configured frame capacity.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            Owned float32 array of shape [N, 6] with rows [x1, y1, x2, y2, score, class_id], best score first.
            Corners are whole pixels of the frame. Class IDs are zero-based indices in COCO category order.
        """
        tensor = self.frame_tensor(frame_rgb)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
            return self.detections(outputs)
        except Exception:
            # A failed run may leave the runner holding a frame, so the next call builds a fresh one.
            self.close()
            raise

    def frame_tensor(self, frame_rgb: np.ndarray) -> Any:
        """Copy the RGB frame into the tensor that inference and both benchmarks take."""
        # A cast would turn a float frame scaled to [0, 1] into a black one, so only uint8 RGB is accepted.
        if frame_rgb.dtype != np.uint8 or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or 0 in frame_rgb.shape:
            raise ValueError(f"expected an HxWx3 uint8 RGB frame, got {frame_rgb.dtype} {list(frame_rgb.shape)}")

        # Neat sizes its preprocessing buffers to the frame capacity set in the constructor.
        height, width = frame_rgb.shape[:2]
        if width > self.max_frame_width or height > self.max_frame_height:
            raise ValueError(
                f"frame {width}x{height} exceeds the configured {self.max_frame_width}x{self.max_frame_height}"
            )

        # PyNeat rejects a read-only frame and a zero stride, and np.ascontiguousarray keeps both.
        if not frame_rgb.flags.writeable or frame_rgb.strides != (frame_rgb.shape[1] * 3, 3, 1):
            frame_rgb = frame_rgb.copy(order="C")
        return pyneat.Tensor.from_numpy(
            frame_rgb,
            copy=True,
            image_format=pyneat.PixelFormat.RGB,
        )

    @classmethod
    def detections(cls, outputs: list[Any]) -> np.ndarray:
        """Read Neat's native BoxDecode result into an owned array."""
        if not outputs:
            raise RuntimeError("YOLOv8l returned no output tensors")

        decoded = pyneat.decode_bbox(outputs, strict=True)
        if len(decoded) != 1:
            raise RuntimeError(f"expected one detection tensor, got {len(decoded)}")

        boxes = decoded[0].to_numpy(copy=True)
        if boxes.ndim != 2 or boxes.shape[1] != 6:
            raise RuntimeError(f"expected detections with shape [N, 6], got {boxes.shape}")

        if not np.isfinite(boxes).all():
            raise RuntimeError("YOLOv8l returned non-finite detections")

        labels = boxes[:, 5]
        if ((labels < 0) | (labels >= cls.NUM_CLASSES) | (labels != np.floor(labels))).any():
            raise RuntimeError("YOLOv8l returned an invalid class index")

        return boxes

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        """Find the single YOLOv8l detector archive in the extracted package."""
        if not model_package_dir.is_dir():
            hint = ". Unzip the downloaded package first" if model_package_dir.suffix.lower() == ".zip" else ""
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}{hint}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) == 1:
            mpk = mpks[0]
            # YOLOv8l build names contain no underscores, so the last separator ends the model ID.
            model_id, _, build = mpk.name.removesuffix("_mpk.tar.gz").rpartition("_")
            if model_id == "yolov8l" and build and mpk.is_file():
                return mpk

        found = ", ".join(path.name for path in mpks) or "none"
        raise ValueError(f"expected one yolov8l model MPK in {model_package_dir}, found {found}")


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
        detector = Yolov8l(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with detector:
        boxes = detector.infer(image)

    for x1, y1, x2, y2, score, class_id in boxes:
        print(f"class={int(class_id)} score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
