"""Estimate left-view disparity from a rectified stereo pair with RAFT-Stereo (realtime) on a DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class RaftStereoRealtime:
    """Left-view stereo disparity on a Modalix DevKit from a side-by-side [left | right] RGB frame."""

    GRID_HEIGHT, GRID_WIDTH = 540, 960

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_view_width: int = GRID_WIDTH,
        max_view_height: int = GRID_HEIGHT,
    ) -> None:
        for name, value in (("max_view_width", max_view_width), ("max_view_height", max_view_height)):
            if value < 1:
                raise ValueError(f"{name} must be positive, got {value!r}")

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
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, left_rgb: np.ndarray, right_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> np.ndarray:
        """Run one pass on HWC uint8 RGB stereo views and return float32 [540, 960] disparity in 960-wide pixels."""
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
