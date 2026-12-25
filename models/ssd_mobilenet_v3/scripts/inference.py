"""Detect objects in one image with SSD-MobileNet V3 on a Modalix DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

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


class SsdMobilenetV3:
    """Runs SSD-MobileNet V3 object detection on a Modalix DevKit."""

    # Class index i is COCO category ID i. Neat's decoder never returns class 0, the background.
    NUM_CLASSES = 91
    # TorchVision's settings for this model, except its score threshold of 0.001. On the 5,000 COCO val2017 images, 0.02
    # keeps the FP32 mAP at 0.2099 and lowers AR100 from 0.3180 to 0.3159. Neat's softmax decoder then has less work per
    # frame, because fewer anchors pass.
    TOP_K = 300
    SCORE_THRESHOLD = 0.02
    NMS_IOU_THRESHOLD = 0.55

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_frame_width: int = 1280,
        max_frame_height: int = 720,
        top_k: int = TOP_K,
        score_threshold: float = SCORE_THRESHOLD,
    ) -> None:
        if max_frame_width < 1:
            raise ValueError(f"max_frame_width must be a positive integer, got {max_frame_width!r}")

        if max_frame_height < 1:
            raise ValueError(f"max_frame_height must be a positive integer, got {max_frame_height!r}")

        # BoxDecode output capacity, independent of the default detection limit.
        max_top_k = 65_536
        if not 1 <= top_k <= max_top_k:
            raise ValueError(f"top_k must be from 1 to {max_top_k}, got {top_k!r}")

        if not 0 <= score_threshold < 1:
            raise ValueError(f"score_threshold must be at least 0 and below 1, got {score_threshold!r}")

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
        # Neat divides pixels by 255 first, so these statistics scale them to [-1, 1].
        options.preprocess.normalize.mean = [0.5] * 3
        options.preprocess.normalize.stddev = [0.5] * 3
        options.preprocess.normalize.has_explicit_stats = True

        # Neat reads the anchors, score activation and class count from the shapes of the twelve heads.
        options.decode_type = pyneat.BoxDecodeType.Ssd
        options.top_k = top_k
        options.score_threshold = score_threshold
        options.nms_iou_threshold = self.NMS_IOU_THRESHOLD

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> SsdMobilenetV3:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, frame_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> np.ndarray:
        """Detect objects in an HWC uint8 RGB frame, returning owned float32 [N, 6] rows.

        Each row holds [x1, y1, x2, y2, score, class_id] in frame pixels, with COCO category IDs.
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
        except BaseException:
            # A failed or timed-out run can leave the runner unusable, so the next call builds a new one.
            self.close()
            raise

        return self.detections(outputs)

    @staticmethod
    def frame_tensor(frame_rgb: np.ndarray) -> Any:
        # A cast would turn a float frame scaled to [0, 1] into a black one, so only uint8 RGB is accepted.
        if frame_rgb.dtype != np.uint8 or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or 0 in frame_rgb.shape:
            raise ValueError(f"expected an HxWx3 uint8 RGB frame, got {frame_rgb.dtype} {list(frame_rgb.shape)}")

        # PyNeat rejects a read-only frame and a zero stride, and np.ascontiguousarray keeps both.
        if not frame_rgb.flags.writeable or frame_rgb.strides != (frame_rgb.shape[1] * 3, 3, 1):
            frame_rgb = frame_rgb.copy(order="C")

        return pyneat.Tensor.from_numpy(frame_rgb, copy=True, image_format=pyneat.PixelFormat.RGB)

    @classmethod
    def detections(cls, outputs: list[Any]) -> np.ndarray:
        decoded = pyneat.decode_bbox(outputs, strict=True)
        if len(decoded) != 1:
            raise RuntimeError(f"expected one detection tensor, got {len(decoded)}")

        boxes = decoded[0].to_numpy(copy=True)
        if boxes.ndim != 2 or boxes.shape[1] != 6:
            raise RuntimeError(f"expected detections with shape [N, 6], got {boxes.shape}")

        if not np.isfinite(boxes).all():
            raise RuntimeError("SSD-MobileNet V3 returned non-finite detections")

        labels = boxes[:, 5]
        if ((labels < 1) | (labels >= cls.NUM_CLASSES)).any():
            raise RuntimeError("SSD-MobileNet V3 returned an invalid class index")

        return boxes

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks = [path for path in sorted(model_package_dir.glob("*_mpk.tar.gz")) if path.is_file()]
        if len(mpks) != 1:
            raise ValueError(f"expected one *_mpk.tar.gz in {model_package_dir}, found {len(mpks)}")

        return mpks[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="one image file")
    args = parser.parse_args(argv)

    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise SystemExit(f"could not read image: {args.input}")

    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]

    try:
        detector = SsdMobilenetV3(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with detector:
        boxes = detector.infer(image)

    for x1, y1, x2, y2, score, class_id in boxes:
        print(f"class={int(class_id)} score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
