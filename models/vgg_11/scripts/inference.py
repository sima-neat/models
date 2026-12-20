"""Classify one image into the 1,000 ImageNet classes with VGG-11 on a Modalix DevKit.

Activate the PyNeat environment, install Pillow, and unzip the model package into vgg_11/. Then run

    python inference.py --model-package-dir vgg_11 --input frame.jpg

The command prints the highest-scoring ImageNet class index and its raw logit.
"""

# Copied from models/resnet_18/scripts/inference.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pyneat
from PIL import Image, UnidentifiedImageError


class Vgg11:
    """Runs VGG-11 ImageNet classification on a Modalix DevKit.

    Attributes:
        model: Configured pyneat.Model that takes the float32 224x224x3 image prepare_image() returns.
    """

    # ImageNet evaluation preprocessing, as calibration.py applies it: bilinear resize of the shorter side to 256,
    # a centered 224x224 crop, then ImageNet mean and standard deviation in RGB order.
    SHORTEST_EDGE = 256
    CROP = 224
    RESCALE = np.float32(1 / 255)
    MEAN = np.asarray([0.485, 0.456, 0.406], np.float32)
    STD = np.asarray([0.229, 0.224, 0.225], np.float32)

    NUM_CLASSES = 1000
    INFERENCE_TIMEOUT_MS = 120_000

    def __init__(self, model_package_dir: str | Path) -> None:
        """Checks the package and configures the model without running it.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
        """
        mpk = self._find_mpk(Path(model_package_dir))

        # The CPU resizes, crops and normalizes the image. Neat still quantizes and tessellates it.
        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Tensor
        options.preprocess.resize.enable = pyneat.AutoFlag.Off
        options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
        options.preprocess.normalize.enable = pyneat.AutoFlag.Off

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
            image: HWC uint8 RGB image of any size.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            Owned float32 array of shape [1000] holding raw class logits in sorted ImageNet-1k WordNet order.
        """
        tensors = self.image_inputs(image)
        if self._runner is None:
            self._runner = self.model.build(tensors)

        try:
            outputs = self._runner.run(tensors, timeout_ms=timeout_ms)
        except Exception:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self.logits(outputs)

    @classmethod
    def image_inputs(cls, image: np.ndarray) -> list[Any]:
        """Prepare one RGB image on the CPU, the input infer() gives the model."""
        return [pyneat.Tensor.from_numpy(cls.prepare_image(image), copy=True)]

    @classmethod
    def prepare_image(cls, image: np.ndarray) -> np.ndarray:
        """ImageNet preprocessing: bilinear resize of the shorter side to 256, center crop to 224, normalization.

        Args:
            image: Nonempty HWC uint8 RGB image.

        Returns:
            Owned C-contiguous float32 [224, 224, 3] HWC image.
        """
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

        # The crop offset rounds half to even, as round() does in calibration.py, so an odd margin of 117 pixels
        # starts the crop at 58 and one of 119 at 60.
        left = round((resized.width - cls.CROP) / 2)
        top = round((resized.height - cls.CROP) / 2)
        cropped = resized.crop((left, top, left + cls.CROP, top + cls.CROP))

        return (np.asarray(cropped, np.float32) * cls.RESCALE - cls.MEAN) / cls.STD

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
    """The image as HWC uint8 RGB, decoded with Pillow without applying its EXIF orientation."""
    try:
        with Image.open(path) as source:
            return np.asarray(source.convert("RGB"))
    except (OSError, UnidentifiedImageError) as error:
        raise SystemExit(f"could not read image: {path} ({error})") from None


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
        classifier = Vgg11(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with classifier:
        image = _read_rgb(args.input)
        scores = classifier.infer(image)
        top_class = int(np.argmax(scores))
        print(f"class={top_class} logit={scores[top_class]:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
