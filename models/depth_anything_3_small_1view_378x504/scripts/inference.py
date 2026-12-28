"""Estimate relative depth and confidence from one image with Depth Anything 3 Small 504x378 on a DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/inference.py

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class DepthAnything3Small1view378x504:
    """Single-view relative depth and confidence on a Modalix DevKit (504x378 cover-resized center crop)."""

    GRID_HEIGHT, GRID_WIDTH = 378, 504
    # Neat crops from images up to this wide and tall.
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
        # Neat takes the crop's size from the MPK.
        options.preprocess.resize.mode = pyneat.ResizeMode.Crop
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        # Neat's crop has neither the area nor the bicubic filter upstream uses. This one also averages when it shrinks.
        options.preprocess.resize.interpolation = pyneat.ResizeInterpolation.BilinearAntialiased
        options.preprocess.preset = pyneat.NormalizePreset.ImageNet

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> DepthAnything3Small1view378x504:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, image_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> DepthPrediction:
        """Run one pass on an HWC uint8 RGB image and return float32 [378, 504] relative depth and confidence."""
        tensor = self.frame_tensor(image_rgb)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except BaseException:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self.prediction(outputs)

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

    def prediction(self, outputs: list[Any]) -> DepthPrediction:
        if len(outputs) != 2:
            raise RuntimeError(f"Depth Anything 3 expected depth and confidence tensors, got {len(outputs)}")

        maps = []
        for name, tensor in zip(("depth", "confidence"), outputs):
            raw = tensor.to_numpy(copy=True)
            if raw.size != self.GRID_HEIGHT * self.GRID_WIDTH or not np.isfinite(raw).all():
                raise RuntimeError(
                    f"expected a finite {self.GRID_HEIGHT}x{self.GRID_WIDTH} {name} map, got {raw.dtype} {raw.shape}"
                )

            maps.append(np.array(raw.reshape(self.GRID_HEIGHT, self.GRID_WIDTH), dtype=np.float32))

        depth, confidence = maps
        return DepthPrediction(depth=depth, confidence=confidence)

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) != 1:
            raise ValueError(f"expected one *_mpk.tar.gz in {model_package_dir}, found {len(mpks)}")

        return mpks[0]


@dataclass(frozen=True, eq=False)
class DepthPrediction:
    """Float32 [378, 504] relative depth (larger for farther points, not meters) and confidence maps."""

    depth: np.ndarray
    confidence: np.ndarray


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="path to one input image")
    parser.add_argument("--output", type=Path, required=True, help="NumPy .npz file for the depth and confidence maps")
    args = parser.parse_args(argv)

    if not args.input.is_file():
        parser.error(f"expected one image file, got {args.input}")

    if args.output.suffix != ".npz" or args.output.is_dir():
        parser.error(f"--output must name a .npz file, got {args.output}")

    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise SystemExit(f"could not read image: {args.input}")

    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]

    try:
        model = DepthAnything3Small1view378x504(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        prediction = model.infer(image)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.output, depth=prediction.depth, confidence=prediction.confidence)
        depth = prediction.depth
        print(f"{args.output}: relative depth {float(depth.min()):.3f} to {float(depth.max()):.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
