"""Extract image and patch embeddings from one image with DINO ResNet-50 on a Modalix DevKit.

Activate the PyNeat environment and unzip the model package into dino/. Then run

    python inference.py --model-package-dir dino --input frame.jpg

The command prints the shapes and L2 norm of the class embedding and patch embeddings.
"""

# Copied from models/dinov3_vit_s_16/scripts/inference.py

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class DinoResnet50:
    """Extracts DINO ResNet-50 class and 7x7 patch embeddings on a Modalix DevKit.

    Attributes:
        model: Configured pyneat.Model that resizes and normalizes an RGB image before embedding it.
    """

    MAX_SOURCE_SIDE = 4096  # Neat's largest source image. infer() shrinks a larger one first.

    EMBEDDING_DIM = 2048  # same as surgery.HIDDEN_SIZE
    PATCH_COUNT = 49  # same as surgery.PATCHES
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
        # The same stretch as calibration.py. DINO's k-NN evaluation center-crops instead.
        options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        options.preprocess.resize.interpolation = pyneat.ResizeInterpolation.BilinearAntialiased
        options.preprocess.preset = pyneat.NormalizePreset.ImageNet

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
            image: HWC uint8 RGB image that fits the maximum frame size.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            Owned, read-only Embeddings with class_embedding [2048] and patch_embeddings [49, 2048].
        """
        tensor = self.frame_tensor(image)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            return self.embeddings(self._runner.run([tensor], timeout_ms=timeout_ms))
        except BaseException:
            # A failed or timed-out run can leave the runner unusable, so the next call builds a fresh one.
            self.close()
            raise

    def frame_tensor(self, image: np.ndarray) -> Any:
        """Copy an HWC uint8 RGB image into the tensor that inference and both benchmarks take."""
        # A cast would turn a float image scaled to [0, 1] into a black one, so only uint8 RGB is accepted.
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or 0 in image.shape:
            raise ValueError(f"expected an HxWx3 uint8 RGB image, got {image.dtype} {list(image.shape)}")

        height, width = image.shape[:2]
        # Averaging whole blocks of pixels keeps the view and stays close to resizing the original once.
        factor = math.ceil(max(width, height) / self.MAX_SOURCE_SIDE)
        if factor > 1:
            width, height = max(width // factor, 1), max(height // factor, 1)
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
        embedder = DinoResnet50(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with embedder:
        result = embedder.infer(image)
        norm = float(np.linalg.norm(result.class_embedding))
        print(
            f"class_embedding={tuple(result.class_embedding.shape)} norm={norm:.3f} "
            f"patch_embeddings={tuple(result.patch_embeddings.shape)}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
