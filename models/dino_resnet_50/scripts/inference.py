"""Extract image and patch embeddings from one image with DINO ResNet-50 on a Modalix DevKit.

Activate the PyNeat environment, install Pillow, and unzip the model package into dino/. Then run

    python inference.py --model-package-dir dino --input frame.jpg

The command prints the shapes and L2 norm of the class embedding and patch embeddings.
"""

# Copied from models/dinov3_vit_s_16/scripts/inference.py

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyneat
from PIL import Image, UnidentifiedImageError


class DinoResnet50:
    """Extracts DINO ResNet-50 class and 7x7 patch embeddings on a Modalix DevKit.

    Attributes:
        model: Configured pyneat.Model that takes the float32 224x224x3 image prepare_image() returns.
    """

    # DINO's normalization, as calibration.py applies it: an antialiased bilinear resize straight to 224x224, then
    # ImageNet mean and standard deviation in RGB order. DINO's k-NN evaluation center-crops instead.
    SIZE = 224
    RESCALE = np.float32(1 / 255)
    MEAN = np.asarray([0.485, 0.456, 0.406], np.float32)
    STD = np.asarray([0.229, 0.224, 0.225], np.float32)

    EMBEDDING_DIM = 2048  # same as surgery.HIDDEN_SIZE
    PATCH_COUNT = 49  # same as surgery.PATCHES
    INFERENCE_TIMEOUT_MS = 120_000

    def __init__(self, model_package_dir: str | Path) -> None:
        """Checks the package and configures the model without running it.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
        """
        mpk = self._find_mpk(Path(model_package_dir))

        # The CPU resizes and normalizes the image. Neat still quantizes and tessellates it.
        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Tensor
        options.preprocess.resize.enable = pyneat.AutoFlag.Off
        options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
        options.preprocess.normalize.enable = pyneat.AutoFlag.Off

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> DinoResnet50:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the runner and keep the configured model available for benchmarking."""
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, image: np.ndarray, *, timeout_ms: int = INFERENCE_TIMEOUT_MS) -> Embeddings:
        """Runs one synchronous embedding pass on an RGB image.

        Args:
            image: HWC uint8 RGB image of any size.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            Owned, read-only Embeddings with class_embedding [2048] and patch_embeddings [49, 2048].
        """
        tensors = self.image_inputs(image)
        if self._runner is None:
            self._runner = self.model.build(tensors)

        try:
            return self.embeddings(self._runner.run(tensors, timeout_ms=timeout_ms))
        except BaseException:
            # A failed or timed-out run can leave the runner unusable, so the next call builds a fresh one.
            self.close()
            raise

    @classmethod
    def image_inputs(cls, image: np.ndarray) -> list[Any]:
        """Prepare one RGB image on the CPU, the input infer() gives the model."""
        return [pyneat.Tensor.from_numpy(cls.prepare_image(image), copy=True)]

    @classmethod
    def prepare_image(cls, image: np.ndarray) -> np.ndarray:
        """calibration.preprocess_image on a decoded image: antialiased bilinear resize to 224x224, normalization.

        Args:
            image: Nonempty HWC uint8 RGB image.

        Returns:
            Owned C-contiguous float32 [224, 224, 3] HWC image.
        """
        # Pillow's bilinear filter antialiases when it shrinks, which OpenCV's does not.
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError(f"expected a nonempty HWC uint8 RGB image, got {image.dtype} {image.shape}")

        resized = Image.fromarray(np.ascontiguousarray(image)).resize((cls.SIZE, cls.SIZE), Image.Resampling.BILINEAR)

        return (np.asarray(resized, np.float32) * cls.RESCALE - cls.MEAN) / cls.STD

    @classmethod
    def embeddings(cls, outputs: list[Any]) -> Embeddings:
        """Read DINO ResNet-50's class and patch embedding tensors into owned, read-only float32 arrays."""
        if len(outputs) != 2:
            raise RuntimeError(f"DINO ResNet-50 expected class and patch embedding tensors, got {len(outputs)}")

        # One vector for the image and one per patch: the class embedding is the smaller output.
        arrays = [output.to_numpy(copy=True) for output in outputs]
        raw_class, raw_patches = sorted(arrays, key=lambda array: array.size)

        if raw_class.dtype != np.float32 or raw_class.shape not in ((cls.EMBEDDING_DIM,), (1, cls.EMBEDDING_DIM)):
            raise RuntimeError(
                f"expected float32 [{cls.EMBEDDING_DIM}] class_embedding, got {raw_class.dtype} {raw_class.shape}"
            )

        patch_shapes = ((cls.PATCH_COUNT, cls.EMBEDDING_DIM), (1, cls.PATCH_COUNT, cls.EMBEDDING_DIM))
        if raw_patches.dtype != np.float32 or raw_patches.shape not in patch_shapes:
            raise RuntimeError(
                f"expected float32 [{cls.PATCH_COUNT}, {cls.EMBEDDING_DIM}] patch_embeddings, "
                f"got {raw_patches.dtype} {raw_patches.shape}"
            )

        class_embedding = np.ascontiguousarray(raw_class.reshape(cls.EMBEDDING_DIM))
        patch_embeddings = np.ascontiguousarray(raw_patches.reshape(cls.PATCH_COUNT, cls.EMBEDDING_DIM))

        if not np.isfinite(class_embedding).all() or not class_embedding.any():
            raise RuntimeError("DINO ResNet-50 returned an invalid class_embedding")

        if not np.isfinite(patch_embeddings).all() or not patch_embeddings.any():
            raise RuntimeError("DINO ResNet-50 returned invalid patch_embeddings")

        class_embedding.setflags(write=False)
        patch_embeddings.setflags(write=False)

        return Embeddings(class_embedding=class_embedding, patch_embeddings=patch_embeddings)

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        """Find the single DINO ResNet-50 archive in the extracted package."""
        model_id = "dino_resnet_50"
        if not model_package_dir.is_dir():
            hint = ". Unzip the downloaded package first" if model_package_dir.suffix.lower() == ".zip" else ""
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}{hint}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) != 1 or not mpks[0].match(f"{model_id}_?*_mpk.tar.gz") or not mpks[0].is_file():
            found = ", ".join(path.name for path in mpks) or "none"
            raise ValueError(
                f"expected one {model_id} model MPK named {model_id}_<build>_mpk.tar.gz "
                f"in {model_package_dir}, found {found}"
            )

        return mpks[0]


@dataclass(frozen=True, eq=False)
class Embeddings:
    """Owned, read-only float32 embeddings, valid after the model closes.

    Attributes:
        class_embedding: [2048] vector describing the whole image, the mean of patch_embeddings.
        patch_embeddings: [49, 2048] vectors, one per location of the last stage's 7x7 feature map in
            row-major order, 32 pixels apart.
    """

    class_embedding: np.ndarray
    patch_embeddings: np.ndarray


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
        embedder = DinoResnet50(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with embedder:
        image = _read_rgb(args.input)
        result = embedder.infer(image)
        norm = float(np.linalg.norm(result.class_embedding))
        print(
            f"class_embedding={tuple(result.class_embedding.shape)} norm={norm:.3f} "
            f"patch_embeddings={tuple(result.patch_embeddings.shape)}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
