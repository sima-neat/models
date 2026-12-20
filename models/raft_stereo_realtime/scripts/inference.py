"""Estimate the left view's disparity from one rectified stereo pair with RAFT-Stereo (realtime) on a DevKit.

Activate the PyNeat environment, unzip the model package into raft/, and run this command with a rectified left and
right view of the same size.

    python inference.py --model-package-dir raft --input left.png right.png --output disparity.npy

The command saves a 540x960 float32 disparity map in pixels of the 960-pixel-wide model grid, and prints its path
and median disparity.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class RaftStereoRealtime:
    """Estimates the left view's disparity from a rectified RGB stereo pair on a Modalix DevKit.

    The model takes both views side by side, [left | right], as one 1920x540 frame. Neat stretches the
    joined frame to that size, which scales each view to 960x540, and applies ImageNet normalization.

    Attributes:
        model: Configured pyneat.Model with Neat stretch preprocessing and ImageNet normalization.
        max_view_width: Widest view, in pixels, that infer() accepts.
        max_view_height: Tallest view, in pixels, that infer() accepts.
    """

    GRID_HEIGHT, GRID_WIDTH = 540, 960

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_view_width: int = GRID_WIDTH,
        max_view_height: int = GRID_HEIGHT,
    ) -> None:
        """Loads the model package and configures Neat preprocessing for one side-by-side pair.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
            max_view_width: Widest view, in pixels, that infer() accepts.
            max_view_height: Tallest view, in pixels, that infer() accepts.
        """
        for name, value in (("max_view_width", max_view_width), ("max_view_height", max_view_height)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        mpk = self._find_mpk(Path(model_package_dir))

        self.max_view_width = max_view_width
        self.max_view_height = max_view_height

        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Image
        # The joined frame holds two views side by side.
        options.preprocess.input_max_width = 2 * max_view_width
        options.preprocess.input_max_height = max_view_height
        options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        options.preprocess.preset = pyneat.NormalizePreset.ImageNet

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> RaftStereoRealtime:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the runner and keep the configured model available for benchmarking."""
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, left_rgb: np.ndarray, right_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> np.ndarray:
        """Runs one synchronous disparity pass on a rectified stereo pair.

        Args:
            left_rgb: HWC uint8 RGB left view fitting within max_view_width x max_view_height.
            right_rgb: HWC uint8 RGB right view with the same shape as left_rgb.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            Owned float32 array of shape [540, 960]: the left view's disparity in pixels of the 960-pixel-wide model
            grid. The scene point at left grid pixel (y, x) appears at right grid pixel (y, x - disparity[y, x]).
            For views W pixels wide, multiply by W / 960 to get disparity in view pixels.
        """
        tensor = self.stereo_tensor(left_rgb, right_rgb)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except Exception:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self.disparity_map(outputs)

    def stereo_tensor(self, left_rgb: np.ndarray, right_rgb: np.ndarray) -> Any:
        """Join the views as one [left | right] RGB frame and copy it, so the caller's arrays stay independent."""
        left, right = np.asarray(left_rgb), np.asarray(right_rgb)
        for name, view in (("left_rgb", left), ("right_rgb", right)):
            if view.ndim != 3 or view.shape[2] != 3 or view.shape[0] < 1 or view.shape[1] < 1:
                raise ValueError(f"{name}: expected a non-empty HWC uint8 RGB view, got shape {view.shape}")
            if view.dtype != np.uint8:
                raise ValueError(f"{name}: expected a uint8 RGB view, got dtype {view.dtype}")

        if left.shape != right.shape:
            raise ValueError(f"the views must have one shape, got {left.shape} and {right.shape}")

        height, width = left.shape[:2]
        if width > self.max_view_width or height > self.max_view_height:
            raise ValueError(
                f"view size {width}x{height} exceeds configured capacity {self.max_view_width}x{self.max_view_height}"
            )

        frame = np.concatenate([left, right], axis=1)
        return pyneat.Tensor.from_numpy(frame, copy=True, image_format=pyneat.PixelFormat.RGB)

    def disparity_map(self, outputs: list[Any]) -> np.ndarray:
        """Copy the model's disparity into an owned float32 [540, 960] array, rejecting other sizes or nonfinite
        values."""
        if len(outputs) != 1:
            raise RuntimeError(f"RAFT-Stereo expected one disparity tensor, got {len(outputs)}")

        raw = outputs[0].to_numpy(copy=True)
        if raw.size != self.GRID_HEIGHT * self.GRID_WIDTH or not np.isfinite(raw).all():
            raise RuntimeError(
                f"expected a finite {self.GRID_HEIGHT}x{self.GRID_WIDTH} disparity, got {raw.dtype} {raw.shape}"
            )

        return np.array(raw.reshape(self.GRID_HEIGHT, self.GRID_WIDTH), dtype=np.float32)

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        model_id = "raft_stereo_realtime"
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

    left, right = (_read_rgb(path) for path in args.input)
    height, width = left.shape[:2]

    try:
        model = RaftStereoRealtime(args.model_package_dir, max_view_width=width, max_view_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        disparity = model.infer(left, right)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, disparity)
        print(f"{args.output}: median disparity {float(np.median(disparity)):.2f} px on the 960x540 grid")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
