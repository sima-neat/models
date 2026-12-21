"""Extract image and patch embeddings from one image with DINO ResNet-50 on a Modalix DevKit.

See docs/getting-started.md for environment setup and package extraction.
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
    """Extracts DINO ResNet-50 class and 7x7 patch embeddings on a Modalix DevKit."""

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
        if max_frame_width < 1 or max_frame_height < 1:
            raise ValueError(f"max frame size must be positive, got {max_frame_width}x{max_frame_height}")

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
        options.preprocess.resize.interpolation = pyneat.ResizeInterpolation.Bilinear
        options.preprocess.preset = pyneat.NormalizePreset.ImageNet

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> DinoResnet50:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, image: np.ndarray, *, timeout_ms: int = INFERENCE_TIMEOUT_MS) -> Embeddings:
        """Return owned float32 class_embedding [2048] and patch_embeddings [49, 2048] for an HWC uint8 RGB image."""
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

        return Embeddings(class_embedding=class_embedding, patch_embeddings=patch_embeddings)

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) != 1 or not mpks[0].is_file():
            found = ", ".join(path.name for path in mpks) or "none"
            raise ValueError(f"expected one *_mpk.tar.gz in {model_package_dir}, found {found}")

        return mpks[0]


@dataclass(frozen=True, eq=False)
class Embeddings:
    class_embedding: np.ndarray
    patch_embeddings: np.ndarray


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
