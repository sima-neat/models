"""Estimate left-view disparity from a rectified stereo pair with LAS2-M on a DevKit.

See docs/getting-started.md for environment setup and package preparation.
"""

# Copied from models/lightstereo_s/scripts/inference.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class Las2M:
    """Left-view stereo disparity on a Modalix DevKit from an RGB frame holding the left view above the right."""

    GRID_HEIGHT, GRID_WIDTH = 352, 640
    # The wide builds take the same view stretched to more columns, which Neat's resize does.
    WIDE_GRID_WIDTHS = (960, 1280)
    # Neat resizes frames up to 4096x4096, and the joined frame is two views high.
    MAX_VIEW_WIDTH, MAX_VIEW_HEIGHT = 4096, 2048

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_view_width: int = 1280,
        max_view_height: int = 720,
    ) -> None:
        for name, value, limit in (
            ("max_view_width", max_view_width, self.MAX_VIEW_WIDTH),
            ("max_view_height", max_view_height, self.MAX_VIEW_HEIGHT),
        ):
            if not 1 <= value <= limit:
                raise ValueError(f"{name} must be from 1 to {limit}, got {value!r}")

        mpk = self._find_mpk(Path(model_package_dir))

        self.max_view_width = max_view_width
        self.max_view_height = max_view_height

        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Image
        # The joined frame holds one view above the other.
        options.preprocess.input_max_width = max_view_width
        options.preprocess.input_max_height = 2 * max_view_height
        options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        options.preprocess.preset = pyneat.NormalizePreset.ImageNet

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> Las2M:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, left_rgb: np.ndarray, right_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> np.ndarray:
        """Run one pass on HWC uint8 RGB stereo views and return float32 [352, 640] disparity in 640-wide pixels.

        A wide build returns its own 960 or 1280 columns, with the disparity in those pixels."""
        tensor = self.stereo_tensor(left_rgb, right_rgb)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except BaseException:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self.disparity_map(outputs)

    def stereo_tensor(self, left_rgb: np.ndarray, right_rgb: np.ndarray) -> Any:
        for name, view in (("left_rgb", left_rgb), ("right_rgb", right_rgb)):
            # A cast would turn a float view scaled to [0, 1] into a black one, so only uint8 RGB is accepted.
            if view.dtype != np.uint8 or view.ndim != 3 or view.shape[2] != 3 or 0 in view.shape:
                raise ValueError(f"{name}: expected an HxWx3 uint8 RGB view, got {view.dtype} {list(view.shape)}")

        if left_rgb.shape != right_rgb.shape:
            raise ValueError(f"the views must have one shape, got {left_rgb.shape} and {right_rgb.shape}")

        # Neat sizes its preprocessing buffers to the capacity set in the constructor.
        height, width = left_rgb.shape[:2]
        if width > self.max_view_width or height > self.max_view_height:
            raise ValueError(
                f"view {width}x{height} exceeds the configured {self.max_view_width}x{self.max_view_height}"
            )

        frame = np.concatenate([left_rgb, right_rgb], axis=0)

        return pyneat.Tensor.from_numpy(frame, copy=True, image_format=pyneat.PixelFormat.RGB)

    def disparity_map(self, outputs: list[Any]) -> np.ndarray:
        if len(outputs) != 1:
            raise RuntimeError(f"LAS2-M expected one disparity tensor, got {len(outputs)}")

        raw = outputs[0].to_numpy(copy=True)
        widths = (self.GRID_WIDTH, *self.WIDE_GRID_WIDTHS)
        if raw.size not in [self.GRID_HEIGHT * width for width in widths] or not np.isfinite(raw).all():
            raise RuntimeError(
                f"expected a finite disparity of {self.GRID_HEIGHT} rows and one of {widths} columns, "
                f"got {raw.dtype} {raw.shape}"
            )

        return np.array(raw.reshape(self.GRID_HEIGHT, -1), dtype=np.float32)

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
        "--model-package-dir", type=Path, required=True, help="folder holding the MPK, such as the copied model/ folder"
    )
    parser.add_argument(
        "--input", type=Path, nargs=2, required=True, metavar=("LEFT", "RIGHT"), help="rectified left and right views"
    )
    parser.add_argument("--output", type=Path, required=True, help="NumPy .npy file for the disparity map")
    args = parser.parse_args(argv)

    for path in args.input:
        if not path.is_file():
            parser.error(f"expected one image file per view, got {path}")

    if args.output.suffix != ".npy" or args.output.is_dir():
        parser.error(f"--output must name a .npy file, got {args.output}")

    views = []
    for path in args.input:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise SystemExit(f"could not read image: {path}")
        views.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    left, right = views
    height, width = left.shape[:2]
    if right.shape != left.shape:
        parser.error(f"the views must have one size, got {width}x{height} and {right.shape[1]}x{right.shape[0]}")

    try:
        model = Las2M(args.model_package_dir, max_view_width=width, max_view_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        disparity = model.infer(left, right)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, disparity)
        print(
            f"{args.output}: median disparity {float(np.median(disparity)):.2f} px "
            f"on the {disparity.shape[1]}x{disparity.shape[0]} grid"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
