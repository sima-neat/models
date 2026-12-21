"""Classify one image into the 1,000 ImageNet classes with ViT-B/16 on a Modalix DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

# Copied from models/resnet_18/scripts/inference.py

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class VitB16:
    """Runs ViT-B/16 ImageNet classification on a Modalix DevKit."""

    MAX_SOURCE_SIDE = 4096  # Neat's largest source image. infer() shrinks larger images first.

    NUM_CLASSES = 1000
    INFERENCE_TIMEOUT_MS = 120_000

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

        self.max_frame_width = min(max_frame_width, self.MAX_SOURCE_SIDE)
        self.max_frame_height = min(max_frame_height, self.MAX_SOURCE_SIDE)

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = self.max_frame_width
        options.preprocess.input_max_height = self.max_frame_height
        # The checkpoint's processor resizes to the input size without keeping the aspect ratio.
        options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        options.preprocess.resize.interpolation = pyneat.ResizeInterpolation.Bilinear
        # Neat scales pixels to [0, 1] before it applies these.
        options.preprocess.normalize.mean = [0.5, 0.5, 0.5]
        options.preprocess.normalize.stddev = [0.5, 0.5, 0.5]
        options.preprocess.normalize.has_explicit_stats = True

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> VitB16:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, image: np.ndarray, *, timeout_ms: int = INFERENCE_TIMEOUT_MS) -> np.ndarray:
        """Classify an HWC uint8 RGB image and return owned float32 [1000] ImageNet-1k logits."""
        tensor = self.frame_tensor(image)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except BaseException:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self.logits(outputs)

    def frame_tensor(self, image: np.ndarray) -> Any:
        # A cast would turn a float image scaled to [0, 1] into a black one, so only uint8 RGB is accepted.
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or 0 in image.shape:
            raise ValueError(f"expected an HxWx3 uint8 RGB image, got {image.dtype} {list(image.shape)}")

        height, width = image.shape[:2]
        # Averaging whole pixel blocks keeps the view, which cutting the image would shift.
        factor = math.ceil(max(width, height) / self.MAX_SOURCE_SIDE)
        if factor > 1:
            width, height = max(1, width // factor), max(1, height // factor)
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

        if width > self.max_frame_width or height > self.max_frame_height:
            raise ValueError(
                f"image {width}x{height} exceeds the configured {self.max_frame_width}x{self.max_frame_height}"
            )

        # PyNeat rejects a read-only image and a zero stride, and np.ascontiguousarray keeps both.
        if not image.flags.writeable or image.strides != (width * 3, 3, 1):
            image = image.copy(order="C")

        return pyneat.Tensor.from_numpy(image, copy=True, image_format=pyneat.PixelFormat.RGB)

    @classmethod
    def logits(cls, outputs: list[Any]) -> np.ndarray:
        if len(outputs) != 1:
            raise RuntimeError(f"ViT-B/16 expected one logits tensor, got {len(outputs)}")

        raw = outputs[0].to_numpy(copy=True)
        if raw.dtype != np.float32 or raw.shape not in ((cls.NUM_CLASSES,), (1, cls.NUM_CLASSES)):
            raise RuntimeError(f"expected float32 [{cls.NUM_CLASSES}] logits, got {raw.dtype} {raw.shape}")

        scores = np.ascontiguousarray(raw.reshape(cls.NUM_CLASSES))
        if not np.isfinite(scores).all():
            raise RuntimeError("ViT-B/16 returned non-finite logits")

        return scores

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks = sorted(path for path in model_package_dir.glob("*_mpk.tar.gz") if path.is_file())
        if len(mpks) != 1:
            found = ", ".join(path.name for path in mpks) or "none"
            raise ValueError(f"expected one *_mpk.tar.gz in {model_package_dir}, found {found}")

        return mpks[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="one image file")
    args = parser.parse_args(argv)

    if args.input.is_dir():
        parser.error(f"expected one image file, got directory: {args.input}")

    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise SystemExit(f"could not read image: {args.input}")

    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]

    try:
        classifier = VitB16(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with classifier:
        scores = classifier.infer(image)
        top_class = int(np.argmax(scores))
        print(f"class={top_class} logit={scores[top_class]:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
