"""Recognize one handwritten digit with MNIST CNN on a Modalix DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class MnistCnn:
    """Recognizes the handwritten digit, 0 to 9, that an image crop shows."""

    IMAGE_SIZE = 28
    NUM_CLASSES = 10
    INFERENCE_TIMEOUT_MS = 120_000

    def __init__(self, model_package_dir: str | Path) -> None:
        mpk = self._find_mpk(Path(model_package_dir))

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.GRAY8
        # prepare_image() shrinks every crop to the model's input size.
        options.preprocess.input_max_width = self.IMAGE_SIZE
        options.preprocess.input_max_height = self.IMAGE_SIZE
        # The default mean 0 and stddev 1, marked explicit, turn normalization on: pixels / 255.
        options.preprocess.normalize.has_explicit_stats = True

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> MnistCnn:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, image: np.ndarray, *, timeout_ms: int = INFERENCE_TIMEOUT_MS) -> Prediction:
        """Recognize the digit in a uint8 crop, HWC RGB or HW grayscale, with a margin around the digit."""
        tensors = self.image_inputs(image)
        if self._runner is None:
            self._runner = self.model.build(tensors)

        try:
            outputs = self._runner.run(tensors, timeout_ms=timeout_ms)
        except BaseException:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self.prediction(outputs)

    @classmethod
    def image_inputs(cls, image: np.ndarray) -> list[Any]:
        digit = cls.prepare_image(image)

        return [pyneat.Tensor.from_numpy(digit, copy=True, image_format=pyneat.PixelFormat.GRAY8)]

    @classmethod
    def prepare_image(cls, image: np.ndarray) -> np.ndarray:
        """Return the crop as MNIST stores a digit: 28x28 grayscale, white on black."""
        if image.dtype != np.uint8 or not image.size or image.ndim not in (2, 3) or image.shape[2:] not in ((), (3,)):
            raise ValueError(f"expected a nonempty uint8 HWC RGB or HW grayscale crop, got {image.dtype} {image.shape}")

        # Neat takes GRAY8 only from a GRAY8 input. It does not support converting RGB to grayscale.
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image

        # The crop's border is background, so a bright border means dark ink on paper.
        border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
        if np.median(border) > 127:
            gray = 255 - gray

        # The area filter averages the pixels it merges, which keeps thin strokes.
        return cv2.resize(gray, (cls.IMAGE_SIZE, cls.IMAGE_SIZE), interpolation=cv2.INTER_AREA)

    @classmethod
    def prediction(cls, outputs: list[Any]) -> Prediction:
        if len(outputs) != 1:
            raise RuntimeError(f"expected one logits tensor, got {len(outputs)}")

        logits = outputs[0].to_numpy(copy=True)
        if logits.dtype != np.float32 or logits.size != cls.NUM_CLASSES or not np.isfinite(logits).all():
            raise RuntimeError(f"expected {cls.NUM_CLASSES} finite float32 logits, got {logits.dtype} {logits.shape}")

        scores = np.exp(logits.ravel() - logits.max())
        digit = int(np.argmax(scores))

        return Prediction(digit, float(scores[digit] / scores.sum()))

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks = sorted(path for path in model_package_dir.glob("*_mpk.tar.gz") if path.is_file())
        if len(mpks) != 1:
            found = ", ".join(path.name for path in mpks) or "none"
            raise ValueError(f"expected one *_mpk.tar.gz in {model_package_dir}, found {found}")

        return mpks[0]


@dataclass(frozen=True)
class Prediction:
    """The most likely digit, 0 to 9, and its softmax probability."""

    digit: int
    probability: float


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="one image file, cropped to one digit with a margin")
    args = parser.parse_args(argv)

    image = cv2.imread(str(args.input), cv2.IMREAD_GRAYSCALE)
    if image is None:
        parser.error(f"could not read image: {args.input}")

    try:
        classifier = MnistCnn(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with classifier:
        prediction = classifier.infer(image)
        print(f"digit={prediction.digit} probability={prediction.probability:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
