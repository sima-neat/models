"""Extract keypoints and descriptors from one image with SuperPoint Open on a DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

# Copied from models/yolo26n/scripts/inference.py

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class SuperpointOpen:
    """SuperPoint Open keypoint and descriptor extractor on a fixed 640x480 grid."""

    IMAGE_SIZE = (640, 480)
    # Neat resizes frames up to this wide and tall.
    MAX_SOURCE_SIDE = 4096

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        top_k: int = 1_000,
        profile: pyneat.SuperPointProfile = pyneat.SuperPointProfile.MagicLeapDemoV1,
        score_threshold: float | None = None,
        max_frame_width: int = 1280,
        max_frame_height: int = 720,
    ) -> None:
        if top_k < 1:
            raise ValueError(f"top_k must be positive, got {top_k!r}")

        if profile not in (pyneat.SuperPointProfile.MagicLeapDemoV1, pyneat.SuperPointProfile.LightGlueV1):
            raise ValueError(f"expected MagicLeapDemoV1 or LightGlueV1, got {profile!r}")

        if score_threshold is not None and not 0 <= score_threshold <= 1:
            raise ValueError(f"score_threshold must be between 0 and 1, got {score_threshold!r}")

        for name, value in (("max_frame_width", max_frame_width), ("max_frame_height", max_frame_height)):
            if not 1 <= value <= self.MAX_SOURCE_SIDE:
                raise ValueError(f"{name} must be from 1 to {self.MAX_SOURCE_SIDE}, got {value!r}")

        mpk = self._find_mpk(Path(model_package_dir))
        self.top_k = top_k
        self.profile = profile
        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.GRAY8
        options.preprocess.input_max_width = max_frame_width
        options.preprocess.input_max_height = max_frame_height
        options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        # This filter averages when it shrinks, like the area filter that prepares the calibration images.
        options.preprocess.resize.interpolation = pyneat.ResizeInterpolation.BilinearAntialiased
        # The default mean 0 and stddev 1, marked explicit, turn normalization on: pixels / 255.
        options.preprocess.normalize.has_explicit_stats = True

        options.decode_type = pyneat.BoxDecodeType.SuperPoint
        options.superpoint.profile = profile
        options.top_k = top_k
        # Unset, the profile's own threshold applies: 0.015 for MagicLeapDemoV1 and 0.0005 for LightGlueV1.
        if score_threshold is not None:
            options.score_threshold = score_threshold

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> SuperpointOpen:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, frame_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> Features:
        """Extract features from an HWC uint8 RGB frame; keypoints are (x, y) pixels on the 640x480 grid."""
        tensor = self.frame_tensor(frame_rgb)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except BaseException:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise
        decoded = pyneat.decode_superpoint(outputs)
        if len(decoded) != 1:
            raise RuntimeError(f"expected one SuperPoint Open result, got {len(decoded)}")

        points = decoded[0]
        keypoints = points.keypoints.to_numpy(copy=True)
        scores = points.scores.to_numpy(copy=True)
        descriptors = points.descriptors.to_numpy(copy=True)

        count = len(keypoints)
        if count > self.top_k or descriptors.shape != (count, 256):
            raise RuntimeError(f"expected at most {self.top_k} descriptors of length 256, got {descriptors.shape}")

        if not ((keypoints >= 0) & (keypoints < self.IMAGE_SIZE)).all():
            raise RuntimeError("SuperPoint Open returned keypoints outside the 640x480 grid")

        if not np.isfinite(scores).all() or (np.diff(scores) > 0).any():
            raise RuntimeError("expected finite SuperPoint Open scores in descending order")

        if not np.allclose(np.linalg.norm(descriptors, axis=1), 1):
            raise RuntimeError("expected unit-length SuperPoint Open descriptors")

        return Features(keypoints, scores, descriptors, self.IMAGE_SIZE)

    def frame_tensor(self, frame_rgb: np.ndarray) -> Any:
        if frame_rgb.dtype != np.uint8 or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or not frame_rgb.size:
            raise ValueError(f"expected a nonempty HWC uint8 RGB frame, got {frame_rgb.shape} {frame_rgb.dtype}")

        height, width = frame_rgb.shape[:2]
        if width > self.max_frame_width or height > self.max_frame_height:
            raise ValueError(
                f"frame {width}x{height} exceeds the configured {self.max_frame_width}x{self.max_frame_height}"
            )

        # SuperPoint takes a weighted mix of the channels. Neat's RGB to GRAY8 conversion keeps only red.
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)

        return pyneat.Tensor.from_numpy(gray, copy=True, image_format=pyneat.PixelFormat.GRAY8)

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) != 1:
            raise ValueError(f"expected one *_mpk.tar.gz in {model_package_dir}, found {len(mpks)}")

        return mpks[0]


@dataclass(frozen=True, eq=False)
class Features:
    """Float32 [N, 2] (x, y) keypoints, descending [N] scores, [N, 256] unit descriptors, and model (width, height)."""

    keypoints: np.ndarray
    scores: np.ndarray
    descriptors: np.ndarray
    image_size: tuple[int, int]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-package-dir", type=Path, required=True, help="directory of the extracted package")
    parser.add_argument("--input", type=Path, required=True, help="one image file")
    args = parser.parse_args(argv)

    image = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        parser.error(f"could not read image: {args.input}")

    frame_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = frame_rgb.shape[:2]

    try:
        extractor = SuperpointOpen(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with extractor:
        features = extractor.infer(frame_rgb)

    print(f"Keypoints: {len(features.keypoints)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
