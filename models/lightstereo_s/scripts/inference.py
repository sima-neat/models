"""Estimate the left view's disparity from one rectified stereo pair with LightStereo-S on a DevKit.

LightStereo's license does not permit downloading its package, so compile the model with compile.py. Copy the
model/ folder it writes, build/lightstereo_s/w16a16/model/, to the DevKit as lightstereo/. Activate the PyNeat
environment and run this command with a rectified left and right view, each 960x540.

    python inference.py --model-package-dir lightstereo --input left.png right.png --output disparity.npy

The command saves a 540x960 float32 disparity map in pixels of the left view, and prints its path and median
disparity.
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
    """Estimates the left view's disparity from a rectified 960x540 RGB stereo pair on a Modalix DevKit.

    The model takes both views side by side, [left | right], as one 540x1920 frame. The host scales the frame to
    [0, 1] and applies ImageNet normalization, as OpenStereo's evaluation does, and Neat only quantizes it. The graph
    pads each view to 544x960 itself and returns the 540x960 left view's disparity.

    Attributes:
        model: Configured pyneat.Model taking one [540, 1920, 3] float32 ImageNet-normalized RGB tensor.
    """

    VIEW_HEIGHT, VIEW_WIDTH = 540, 960
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, model_package_dir: str | Path) -> None:
        """Loads the model package and configures a tensor input that Neat only quantizes.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
        """
        mpk = self._find_mpk(Path(model_package_dir))

        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Tensor
        options.preprocess.resize.enable = pyneat.AutoFlag.Off
        options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
        options.preprocess.normalize.enable = pyneat.AutoFlag.Off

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
            left_rgb: HWC uint8 RGB left view, 540x960.
            right_rgb: HWC uint8 RGB right view, 540x960.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            Owned float32 array of shape [540, 960]: the left view's disparity in pixels. The scene point at left pixel
            (y, x) appears at right pixel (y, x - disparity[y, x]).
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
        """Join the views as one [left | right] frame, scale it to [0, 1], normalize it and copy it into a PyNeat
        tensor."""
        views = []
        for name, view in (("left_rgb", np.asarray(left_rgb)), ("right_rgb", np.asarray(right_rgb))):
            if view.shape != (self.VIEW_HEIGHT, self.VIEW_WIDTH, 3):
                raise ValueError(
                    f"{name}: expected a {self.VIEW_WIDTH}x{self.VIEW_HEIGHT} HWC RGB view, got shape {view.shape}"
                )
            if view.dtype != np.uint8:
                raise ValueError(f"{name}: expected a uint8 RGB view, got dtype {view.dtype}")

            views.append((view.astype(np.float32) / np.float32(255) - self.MEAN) / self.STD)

        frame = np.concatenate(views, axis=1)
        return pyneat.Tensor.from_numpy(frame, copy=True)

    def disparity_map(self, outputs: list[Any]) -> np.ndarray:
        """Copy the model's disparity into an owned float32 [540, 960] array, rejecting other sizes or nonfinite
        values."""
        if len(outputs) != 1:
            raise RuntimeError(f"LightStereo-S expected one disparity tensor, got {len(outputs)}")

        raw = outputs[0].to_numpy(copy=True)
        if raw.size != self.VIEW_HEIGHT * self.VIEW_WIDTH or not np.isfinite(raw).all():
            raise RuntimeError(
                f"expected a finite {self.VIEW_HEIGHT}x{self.VIEW_WIDTH} disparity, got {raw.dtype} {raw.shape}"
            )

        return np.array(raw.reshape(self.VIEW_HEIGHT, self.VIEW_WIDTH), dtype=np.float32)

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
        "--input", type=Path, nargs=2, required=True, metavar=("LEFT", "RIGHT"), help="rectified 960x540 views"
    )
    parser.add_argument("--output", type=Path, required=True, help="NumPy .npy file for the disparity map")
    args = parser.parse_args(argv)

    for path in args.input:
        if not path.is_file():
            parser.error(f"expected one image file per view, got {path}")

    if args.output.suffix != ".npy" or args.output.is_dir():
        parser.error(f"--output must name a .npy file, got {args.output}")

    left, right = (_read_rgb(path) for path in args.input)
    for path, view in zip(args.input, (left, right)):
        if view.shape[:2] != (LightstereoS.VIEW_HEIGHT, LightstereoS.VIEW_WIDTH):
            width, height = view.shape[1], view.shape[0]
            parser.error(f"expected a 960x540 view, got {width}x{height}: {path}; scale both views to 960x540 first")

    try:
        model = LightstereoS(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        disparity = model.infer(left, right)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, disparity)
        print(f"{args.output}: median disparity {float(np.median(disparity)):.2f} px")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
