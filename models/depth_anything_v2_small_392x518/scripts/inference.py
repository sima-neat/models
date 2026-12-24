"""Estimate relative inverse depth from one image with Depth Anything V2 Small 518x392 on a DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

# Copied from models/depth_anything_v2_small/scripts/inference.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class DepthAnythingV2Small392x518:
    """Single-view relative inverse depth on a Modalix DevKit (518x392 bicubic stretch)."""

    GRID_HEIGHT, GRID_WIDTH = 392, 518
    # Neat resizes images up to this wide and tall.
    MAX_SOURCE_SIDE = 4096

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_frame_width: int = 1280,
        max_frame_height: int = 720,
    ) -> None:
        for name, value in (("max_frame_width", max_frame_width), ("max_frame_height", max_frame_height)):
            if not 1 <= value <= self.MAX_SOURCE_SIDE:
                raise ValueError(f"{name} must be from 1 to {self.MAX_SOURCE_SIDE}, got {value!r}")

        mpk = self._find_mpk(Path(model_package_dir))

        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height

        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = max_frame_width
        options.preprocess.input_max_height = max_frame_height
        options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        options.preprocess.resize.interpolation = pyneat.ResizeInterpolation.Bicubic
        options.preprocess.preset = pyneat.NormalizePreset.ImageNet

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> DepthAnythingV2Small392x518:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, image_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> np.ndarray:
        """Run one pass on an HWC uint8 RGB image and return float32 [392, 518] relative inverse depth."""
        tensor = self.frame_tensor(image_rgb)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except BaseException:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self.inverse_depth(outputs)

    def frame_tensor(self, image_rgb: np.ndarray) -> Any:
        # A cast would turn a float image scaled to [0, 1] into a black one, so only uint8 RGB is accepted.
        if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or 0 in image_rgb.shape:
            raise ValueError(f"expected an HxWx3 uint8 RGB image, got {image_rgb.dtype} {list(image_rgb.shape)}")

        # Neat sizes its preprocessing buffers to the capacity set in the constructor.
        height, width = image_rgb.shape[:2]
        if width > self.max_frame_width or height > self.max_frame_height:
            raise ValueError(
                f"image {width}x{height} exceeds the configured {self.max_frame_width}x{self.max_frame_height}"
            )

        # PyNeat rejects a read-only image and a zero stride, and np.ascontiguousarray keeps both.
        if not image_rgb.flags.writeable or image_rgb.strides != (width * 3, 3, 1):
            image_rgb = image_rgb.copy(order="C")

        return pyneat.Tensor.from_numpy(image_rgb, copy=True, image_format=pyneat.PixelFormat.RGB)

    def inverse_depth(self, outputs: list[Any]) -> np.ndarray:
        if len(outputs) != 1:
            raise RuntimeError(f"Depth Anything V2 expected one predicted_depth tensor, got {len(outputs)}")

        raw = outputs[0].to_numpy(copy=True)
        # Drop singleton batch/channel axes while rejecting a transposed 518x392 map that has the same element count.
        squeezed = np.squeeze(raw)
        if squeezed.shape != (self.GRID_HEIGHT, self.GRID_WIDTH) or not np.isfinite(squeezed).all():
            raise RuntimeError(
                f"expected a finite {self.GRID_HEIGHT}x{self.GRID_WIDTH} depth map, got {raw.dtype} {raw.shape}"
            )

        return np.array(squeezed, dtype=np.float32)

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) != 1:
            raise ValueError(f"expected one *_mpk.tar.gz in {model_package_dir}, found {len(mpks)}")

        return mpks[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="path to one input image")
    parser.add_argument("--output", type=Path, required=True, help="NumPy .npy file for the inverse depth map")
    args = parser.parse_args(argv)

    if not args.input.is_file():
        parser.error(f"expected one image file, got {args.input}")

    if args.output.suffix != ".npy" or args.output.is_dir():
        parser.error(f"--output must name a .npy file, got {args.output}")

    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise SystemExit(f"could not read image: {args.input}")

    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]

    try:
        model = DepthAnythingV2Small392x518(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        inverse_depth = model.infer(image)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, inverse_depth)
        low, high = float(inverse_depth.min()), float(inverse_depth.max())
        print(f"{args.output}: relative inverse depth {low:.3f} to {high:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
