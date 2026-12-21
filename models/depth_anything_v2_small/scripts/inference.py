"""Estimate relative inverse depth from one image with Depth Anything V2 Small on a DevKit.

Activate the PyNeat environment, unzip the model package into da2/, and run this command with an image named
frame.jpg.

    python inference.py --model-package-dir da2 --input frame.jpg --output depth.npy

The command saves the 518x686 relative inverse depth of the resized image as a float32 array, larger for nearer
points, and prints its path and range.
"""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/inference.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class DepthAnythingV2Small:
    """Estimates single-view relative inverse depth on a Modalix DevKit.

    Neat stretches the image to 686x518 with bicubic resampling and applies ImageNet normalization, as the authors'
    inference does for NYU's 640x480 frames. Source pixel (x, y) of a W x H image falls on grid pixel
    (x * 686 / W, y * 518 / H).

    Attributes:
        model: Configured pyneat.Model with Neat stretch preprocessing and ImageNet normalization.
        max_frame_width: Widest image, in pixels, that infer() accepts.
        max_frame_height: Tallest image, in pixels, that infer() accepts.
    """

    GRID_HEIGHT, GRID_WIDTH = 518, 686
    # Neat resizes images up to this wide and tall.
    MAX_SOURCE_SIDE = 4096

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_frame_width: int = 1280,
        max_frame_height: int = 720,
    ) -> None:
        """Loads the model package and configures Neat preprocessing.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
            max_frame_width: Widest RGB image, in pixels, that infer() accepts, up to 4096.
            max_frame_height: Tallest RGB image, in pixels, that infer() accepts, up to 4096.
        """
        for name, value in (("max_frame_width", max_frame_width), ("max_frame_height", max_frame_height)):
            if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= self.MAX_SOURCE_SIDE:
                raise ValueError(f"{name} must be an integer from 1 to {self.MAX_SOURCE_SIDE}, got {value!r}")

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

    def __enter__(self) -> DepthAnythingV2Small:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the runner and keep the configured model available for benchmarking."""
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, image_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> np.ndarray:
        """Runs one synchronous depth pass on an RGB image.

        Args:
            image_rgb: HWC uint8 RGB image that fits max_frame_width x max_frame_height.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            Owned float32 array of shape [518, 686]: relative inverse depth, larger for nearer points. It matches true
            inverse depth only after a per-image scale and shift.
        """
        tensor = self.frame_tensor(image_rgb)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except Exception:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self.inverse_depth(outputs)

    def frame_tensor(self, image_rgb: np.ndarray) -> Any:
        """Copy an HWC uint8 RGB image into the tensor that inference and both benchmarks take."""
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
        """Copy the model's predicted_depth into an owned float32 [518, 686] array, rejecting other sizes or nonfinite
        values."""
        if len(outputs) != 1:
            raise RuntimeError(f"Depth Anything V2 expected one predicted_depth tensor, got {len(outputs)}")

        raw = outputs[0].to_numpy(copy=True)
        if raw.size != self.GRID_HEIGHT * self.GRID_WIDTH or not np.isfinite(raw).all():
            raise RuntimeError(
                f"expected a finite {self.GRID_HEIGHT}x{self.GRID_WIDTH} depth map, got {raw.dtype} {raw.shape}"
            )

        return np.array(raw.reshape(self.GRID_HEIGHT, self.GRID_WIDTH), dtype=np.float32)

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        model_id = "depth_anything_v2_small"
        if not model_package_dir.is_dir():
            hint = "; unzip the downloaded package first" if model_package_dir.suffix.lower() == ".zip" else ""
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}{hint}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) != 1 or not mpks[0].match(f"{model_id}_?*_mpk.tar.gz") or not mpks[0].is_file():
            found = ", ".join(path.name for path in mpks) or "none"
            raise ValueError(
                f"expected one {model_id} model MPK named {model_id}_<build>_mpk.tar.gz "
                f"in {model_package_dir}, found {found}"
            )

        return mpks[0]


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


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

    image = _read_rgb(args.input)
    height, width = image.shape[:2]

    try:
        model = DepthAnythingV2Small(args.model_package_dir, max_frame_width=width, max_frame_height=height)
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
