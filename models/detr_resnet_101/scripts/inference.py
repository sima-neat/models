"""Detect objects in one image with DETR ResNet-101 on a Modalix DevKit.

Activate the PyNeat environment and unzip the model package into detr/. Then run

    python inference.py --model-package-dir detr --input frame.jpg

Each detection lists the COCO category ID, confidence score and box corners in image pixels.
"""

# Copied from models/detr_resnet_50/scripts/inference.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# The FP32 baseline reads the unused COCO category IDs on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


class DetrResnet101:
    """Runs DETR ResNet-101 object detection on a Modalix DevKit.

    Attributes:
        model: Configured pyneat.Model with Neat stretch, ImageNet normalization and DETR box decode.
        top_k: Maximum detections returned per frame.
        score_threshold: Minimum confidence score kept.
    """

    # DETR predicts one box per query and has no more queries than this.
    QUERY_COUNT = 100
    # Class index i is COCO category ID i. The 92nd logit means "no object", and the decoder never returns it.
    CLASSES = 91
    UNUSED_CATEGORIES = (0, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83)

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_frame_width: int = 1280,
        max_frame_height: int = 720,
        # Keep every query, as DETR's own COCO evaluation scores them.
        top_k: int = QUERY_COUNT,
        score_threshold: float = 0.0,
    ) -> None:
        """Loads the model package and configures Neat preprocessing and box decode.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
            max_frame_width: Widest RGB frame, in pixels, that infer() accepts.
            max_frame_height: Tallest RGB frame, in pixels, that infer() accepts.
            top_k: Maximum detections returned per frame, at most QUERY_COUNT.
            score_threshold: Minimum class probability kept, from 0 to 1.
        """
        for name, value in (("max_frame_width", max_frame_width), ("max_frame_height", max_frame_height)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= self.QUERY_COUNT:
            raise ValueError(f"top_k must be an integer from 1 to {self.QUERY_COUNT}, got {top_k!r}")

        if not 0 <= score_threshold <= 1:
            raise ValueError(f"score_threshold must be between 0 and 1, got {score_threshold!r}")

        mpk = self._find_mpk(Path(model_package_dir))

        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height
        self.top_k = top_k
        self.score_threshold = score_threshold

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = max_frame_width
        options.preprocess.input_max_height = max_frame_height
        options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        options.preprocess.preset = pyneat.NormalizePreset.ImageNet

        options.decode_type = pyneat.BoxDecodeType.Detr
        options.top_k = top_k
        options.score_threshold = score_threshold

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> DetrResnet101:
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
            frame_rgb: HWC uint8 RGB image of any size up to the constructor's maximum frame size.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            Float32 array of shape [N, 6], N <= top_k, with rows [x1, y1, x2, y2, score, class_id]. Corners are
            in frame pixels. class_id is the COCO category ID and score the softmax probability of that class.
            The array is owned by the caller and survives later calls and close().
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

        return self.detections(outputs)

    @staticmethod
    def frame_tensor(frame_rgb: np.ndarray) -> Any:
        """Copy the RGB frame into the tensor that inference and the benchmark both take."""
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

    def detections(self, outputs: list[Any]) -> np.ndarray:
        """Read Neat's native DETR BoxDecode result into an owned array without unused COCO categories.

        Neat already applies the softmax, drops "no object", applies the sigmoid to the boxes and scales them to
        the frame, so no step here repeats one.
        """
        decoded = pyneat.decode_bbox(outputs, top_k=self.top_k, strict=True)
        if len(decoded) != 1:
            raise RuntimeError(f"expected one detection tensor, got {len(decoded)}")

        boxes = decoded[0].to_numpy(copy=True)
        if boxes.ndim != 2 or boxes.shape[1] != 6:
            raise RuntimeError(f"expected detections with shape [N, 6], got {boxes.shape}")

        if not np.isfinite(boxes).all():
            raise RuntimeError("DETR ResNet-101 returned non-finite detections")

        labels = boxes[:, 5]
        if ((labels < 0) | (labels >= self.CLASSES) | (labels != np.floor(labels))).any():
            raise RuntimeError("DETR ResNet-101 returned an invalid class index")

        # DETR has unused slots between COCO category IDs.
        return boxes[~np.isin(labels, self.UNUSED_CATEGORIES)]

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        """Find the package's one compressed model MPK, which the runtime reads as it is."""
        model_id = "detr_resnet_101"
        if not model_package_dir.is_dir():
            hint = "; unzip the downloaded package first" if model_package_dir.suffix.lower() == ".zip" else ""
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}{hint}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) != 1 or not mpks[0].match(f"{model_id}_?*_mpk.tar.gz") or not mpks[0].is_file():
            found = ", ".join(path.name for path in mpks) or "none"
            raise ValueError(
                f"expected one {model_id} model MPK named {model_id}_<build>_mpk.tar.gz "
                f"in {model_package_dir}, found {found}"
            )

        return mpks[0]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="one image file")
    args = parser.parse_args(argv)

    try:
        DetrResnet101._find_mpk(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    return args


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _print_detections(boxes: np.ndarray) -> None:
    for x1, y1, x2, y2, score, class_id in boxes:
        print(f"class={int(class_id)} score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    image = _read_rgb(args.input)
    height, width = image.shape[:2]

    with DetrResnet101(args.model_package_dir, max_frame_width=width, max_frame_height=height) as detector:
        boxes = detector.infer(image)
        _print_detections(boxes)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
