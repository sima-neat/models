"""Classify one image into the 1,000 ImageNet classes with EfficientNet-Lite3 on a Modalix DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

# Copied from models/efficientnet_lite0/scripts/inference.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pyneat
from PIL import Image, UnidentifiedImageError


class EfficientnetLite3:
    """Runs EfficientNet-Lite3 ImageNet classification on a Modalix DevKit."""

    # The checkpoint's evaluation preprocessing, as calibration.py applies it: bilinear resize of the shorter side to
    # 331 = 300 / 0.904 rounded down, then a centered 300x300 crop. Neat applies the mean and standard deviation 0.5.
    SHORTEST_EDGE = 331
    CROP = 300

    NUM_CLASSES = 1000
    INFERENCE_TIMEOUT_MS = 120_000

    def __init__(self, model_package_dir: str | Path) -> None:
        mpk = self._find_mpk(Path(model_package_dir))

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = self.CROP
        options.preprocess.input_max_height = self.CROP
        # Neat scales pixels to [0, 1] before it applies these.
        options.preprocess.normalize.mean = [0.5, 0.5, 0.5]
        options.preprocess.normalize.stddev = [0.5, 0.5, 0.5]
        options.preprocess.normalize.has_explicit_stats = True

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> EfficientnetLite3:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, image: np.ndarray, *, timeout_ms: int = INFERENCE_TIMEOUT_MS) -> np.ndarray:
        """Classify an HWC uint8 RGB image and return owned float32 [1000] ImageNet-1k logits."""
        tensors = self.image_inputs(image)
        if self._runner is None:
            self._runner = self.model.build(tensors)

        try:
            outputs = self._runner.run(tensors, timeout_ms=timeout_ms)
        except BaseException:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self.logits(outputs)

    @classmethod
    def image_inputs(cls, image: np.ndarray) -> list[Any]:
        cropped = cls.prepare_image(image)

        return [pyneat.Tensor.from_numpy(cropped, copy=True, image_format=pyneat.PixelFormat.RGB)]

    @classmethod
    def prepare_image(cls, image: np.ndarray) -> np.ndarray:
        # Pillow's bilinear filter antialiases when it shrinks, which OpenCV's does not.
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError(f"expected a nonempty HWC uint8 RGB image, got {image.dtype} {image.shape}")

        height, width = image.shape[:2]
        # The longer side is truncated, as int() does in calibration.py.
        if width <= height:
            size = (cls.SHORTEST_EDGE, int(cls.SHORTEST_EDGE * height / width))
        else:
            size = (int(cls.SHORTEST_EDGE * width / height), cls.SHORTEST_EDGE)

        resized = Image.fromarray(np.ascontiguousarray(image)).resize(size, Image.Resampling.BILINEAR)

        # The crop offset rounds half to even, as round() does in calibration.py and torchvision's CenterCrop.
        left = int(round((resized.width - cls.CROP) / 2.0))
        top = int(round((resized.height - cls.CROP) / 2.0))
        cropped = resized.crop((left, top, left + cls.CROP, top + cls.CROP))

        # A copy, because PyNeat rejects the read-only view of a Pillow image.
        return np.array(cropped)

    @classmethod
    def logits(cls, outputs: list[Any]) -> np.ndarray:
        if len(outputs) != 1:
            raise RuntimeError(f"EfficientNet-Lite3 expected one logits tensor, got {len(outputs)}")

        raw = outputs[0].to_numpy(copy=True)
        if raw.dtype != np.float32 or raw.shape not in ((cls.NUM_CLASSES,), (1, cls.NUM_CLASSES)):
            raise RuntimeError(f"expected float32 [{cls.NUM_CLASSES}] logits, got {raw.dtype} {raw.shape}")

        scores = np.ascontiguousarray(raw.reshape(cls.NUM_CLASSES))
        if not np.isfinite(scores).all():
            raise RuntimeError("EfficientNet-Lite3 returned non-finite logits")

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

    try:
        classifier = EfficientnetLite3(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    try:
        with Image.open(args.input) as source:
            image = np.asarray(source.convert("RGB"))
    except (OSError, UnidentifiedImageError) as error:
        raise SystemExit(f"could not read image: {args.input} ({error})") from None

    with classifier:
        scores = classifier.infer(image)
        top_class = int(np.argmax(scores))
        print(f"class={top_class} logit={scores[top_class]:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
