"""Estimate the left view's disparity from one rectified stereo pair with LightStereo-S on a DevKit.

LightStereo's license does not permit downloading its package, so compile the model with compile.py. Copy the
model/ folder it writes, build/lightstereo_s/w16a16/model/, to the DevKit as lightstereo/. Activate the PyNeat
environment and run this command with a rectified left and right view of the same size.

    python inference.py --model-package-dir lightstereo --input left.png right.png --output disparity.npy

The command saves the left view's disparity as a 540x960 float32 map, in pixels of a 960-pixel-wide view, and prints
its path and median disparity. For views W pixels wide, multiply the disparity by W / 960.
"""

# Copied from models/raft_stereo_realtime/scripts/inference.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class LightstereoS:
    """Estimates the left view's disparity from a rectified RGB stereo pair on a Modalix DevKit.

    The model takes both views side by side, [left | right], as one 1920x540 frame. The CPU joins the views. Neat
    stretches the joined frame to that size, which scales each view to 960x540, and applies ImageNet normalization. The
    graph pads each view to 544x960 itself and returns the 540x960 left view's disparity. Enlarging views narrower than
    960 pixels blends the two pixel columns where they meet.

    Attributes:
        model: Configured pyneat.Model with Neat stretch preprocessing and ImageNet normalization.
        max_view_width: Widest view, in pixels, that infer() accepts.
        max_view_height: Tallest view, in pixels, that infer() accepts.
    """

    GRID_HEIGHT, GRID_WIDTH = 540, 960
    # Neat resizes frames up to 4096x4096, and the joined frame is two views wide.
    MAX_VIEW_WIDTH, MAX_VIEW_HEIGHT = 2048, 4096

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_view_width: int = 1280,
        max_view_height: int = 720,
    ) -> None:
        """Loads the model package and configures Neat preprocessing for one side-by-side pair.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
            max_view_width: Widest view, in pixels, that infer() accepts, up to 2048.
            max_view_height: Tallest view, in pixels, that infer() accepts, up to 4096.
        """
        for name, value, limit in (
            ("max_view_width", max_view_width, self.MAX_VIEW_WIDTH),
            ("max_view_height", max_view_height, self.MAX_VIEW_HEIGHT),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= limit:
                raise ValueError(f"{name} must be an integer from 1 to {limit}, got {value!r}")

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

    def __enter__(self) -> LightstereoS:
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
            left_rgb: HWC uint8 RGB left view that fits max_view_width x max_view_height.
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
        """Join the views as one [left | right] RGB frame and copy it into the tensor every caller runs."""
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

        frame = np.concatenate([left_rgb, right_rgb], axis=1)

        return pyneat.Tensor.from_numpy(frame, copy=True, image_format=pyneat.PixelFormat.RGB)

    def disparity_map(self, outputs: list[Any]) -> np.ndarray:
        """Copy the model's disparity into an owned float32 [540, 960] array, rejecting other sizes or nonfinite
        values."""
        if len(outputs) != 1:
            raise RuntimeError(f"LightStereo-S expected one disparity tensor, got {len(outputs)}")

        raw = outputs[0].to_numpy(copy=True)
        if raw.size != self.GRID_HEIGHT * self.GRID_WIDTH or not np.isfinite(raw).all():
            raise RuntimeError(
                f"expected a finite {self.GRID_HEIGHT}x{self.GRID_WIDTH} disparity, got {raw.dtype} {raw.shape}"
            )

        return np.array(raw.reshape(self.GRID_HEIGHT, self.GRID_WIDTH), dtype=np.float32)

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        model_id = "lightstereo_s"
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

    left, right = (_read_rgb(path) for path in args.input)
    height, width = left.shape[:2]
    if right.shape != left.shape:
        parser.error(f"the views must have one size, got {width}x{height} and {right.shape[1]}x{right.shape[0]}")

    try:
        model = LightstereoS(args.model_package_dir, max_view_width=width, max_view_height=height)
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
