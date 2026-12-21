"""Classify one image into the 1,000 ImageNet classes with VGG-11 on a Modalix DevKit.

Activate the PyNeat environment and unzip the model package into vgg_11/. Then run

    python inference.py --model-package-dir vgg_11 --input frame.jpg

The command prints the highest-scoring ImageNet class index and its raw logit.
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


class Vgg11:
    """Runs VGG-11 ImageNet classification on a Modalix DevKit.

    Attributes:
        model: Configured pyneat.Model that resizes, crops and normalizes an RGB image before classifying it.
    """

    SHORTER_SIDE = 256
    MAX_SOURCE_SIDE = 4096  # Neat's limit for a crop. infer() shrinks larger images first.

    NUM_CLASSES = 1000
    INFERENCE_TIMEOUT_MS = 120_000

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_frame_width: int = 1280,
        max_frame_height: int = 720,
    ) -> None:
        """Checks the package and configures the model without running it.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
            max_frame_width: Widest RGB image, in pixels, that infer() accepts.
            max_frame_height: Tallest RGB image, in pixels, that infer() accepts.
        """
        for name, value in (("max_frame_width", max_frame_width), ("max_frame_height", max_frame_height)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

        mpk = self._find_mpk(Path(model_package_dir))

        self.max_frame_width = min(max_frame_width, self.MAX_SOURCE_SIDE)
        self.max_frame_height = min(max_frame_height, self.MAX_SOURCE_SIDE)

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = self.max_frame_width
        options.preprocess.input_max_height = self.max_frame_height
        options.preprocess.resize.mode = pyneat.ResizeMode.Crop
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        options.preprocess.resize.shorter_side = self.SHORTER_SIDE
        options.preprocess.resize.interpolation = pyneat.ResizeInterpolation.BilinearAntialiased
        options.preprocess.preset = pyneat.NormalizePreset.ImageNet

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> Vgg11:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the runner and keep the configured model available for benchmarking."""
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, image: np.ndarray, *, timeout_ms: int = INFERENCE_TIMEOUT_MS) -> np.ndarray:
        """Runs one synchronous classification pass on an RGB image.

        Args:
            image: HWC uint8 RGB image that fits the configured width and height.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            Owned float32 array of shape [1000] holding raw class logits in sorted ImageNet-1k WordNet order.
        """
        tensor = self.frame_tensor(image)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except Exception:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self.logits(outputs)

    def frame_tensor(self, image: np.ndarray) -> Any:
        """Copy an HWC uint8 RGB image into the tensor that inference and both benchmarks take."""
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
        """Read VGG-11's logits tensor into an owned float32 [1000] array."""
        if len(outputs) != 1:
            raise RuntimeError(f"VGG-11 expected one logits tensor, got {len(outputs)}")

        raw = outputs[0].to_numpy(copy=True)
        if raw.dtype != np.float32 or raw.shape not in ((cls.NUM_CLASSES,), (1, cls.NUM_CLASSES)):
            raise RuntimeError(f"expected float32 [{cls.NUM_CLASSES}] logits, got {raw.dtype} {raw.shape}")

        scores = np.ascontiguousarray(raw.reshape(cls.NUM_CLASSES))
        if not np.isfinite(scores).all():
            raise RuntimeError("VGG-11 returned non-finite logits")

        return scores

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        """Find the single VGG-11 archive in the extracted package."""
        model_id = "vgg_11"
        if not model_package_dir.is_dir():
            hint = ". Unzip the downloaded package first" if model_package_dir.suffix.lower() == ".zip" else ""
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}{hint}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) == 1 and mpks[0].is_file():
            # VGG build names contain no underscores, so the last separator ends the model ID. A prefix match would
            # also accept vgg_11_bn_<build>_mpk.tar.gz.
            found_id, _, build = mpks[0].name.removesuffix("_mpk.tar.gz").rpartition("_")
            if found_id == model_id and build:
                return mpks[0]

        found = ", ".join(path.name for path in mpks) or "none"
        raise ValueError(
            f"expected one {model_id} model MPK named {model_id}_<build>_mpk.tar.gz "
            f"in {model_package_dir}, found {found}"
        )


def _read_rgb(path: Path) -> np.ndarray:
    """The image as HWC uint8 RGB, without applying its EXIF orientation."""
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

    if args.input.is_dir():
        parser.error(f"expected one image file, got directory: {args.input}")

    image = _read_rgb(args.input)
    height, width = image.shape[:2]

    try:
        classifier = Vgg11(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with classifier:
        scores = classifier.infer(image)
        top_class = int(np.argmax(scores))
        print(f"class={top_class} logit={scores[top_class]:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
