"""Find keypoints and descriptors in one image with SuperPoint on a Modalix DevKit.

SuperPoint's license does not permit downloading its package, so compile the model with compile.py. Copy the model/
folder it writes, build/superpoint/w8a8/model/, to the DevKit as superpoint/. Activate the PyNeat environment and
run

    python inference.py --model-package-dir superpoint --input frame.jpg

The command prints the number of detected keypoints, up to 1,000.
"""

# Copied from models/superpoint_open/scripts/inference.py

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyneat


class Superpoint:
    """Extracts SuperPoint features on a fixed 640x480 grid."""

    IMAGE_SIZE = (640, 480)

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        top_k: int = 1_000,
        profile: pyneat.SuperPointProfile = pyneat.SuperPointProfile.MagicLeapDemoV1,
    ) -> None:
        """Loads the model and configures native keypoint and descriptor decoding.

        Args:
            model_package_dir: Directory created by unzipping the model package.
            top_k: Maximum points per image. HPatches scores up to 1,000.
            profile: MagicLeapDemoV1 for HPatches or the profile the matcher expects.
        """
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}")

        if profile not in (pyneat.SuperPointProfile.MagicLeapDemoV1, pyneat.SuperPointProfile.LightGlueV1):
            raise ValueError(f"expected MagicLeapDemoV1 or LightGlueV1, got {profile!r}")

        mpk = self._find_mpk(Path(model_package_dir))
        self.top_k = top_k
        self.profile = profile

        options = pyneat.ModelOptions()

        # The host supplies normalized grayscale. Neat still quantizes and tessellates it.
        options.preprocess.kind = pyneat.InputKind.Tensor
        options.preprocess.resize.enable = pyneat.AutoFlag.Off
        options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
        options.preprocess.normalize.enable = pyneat.AutoFlag.Off

        options.decode_type = pyneat.BoxDecodeType.SuperPoint
        options.superpoint.profile = profile
        options.top_k = top_k

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> Superpoint:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the runner and keep the configured model available for benchmarking."""
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, frame_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> Features:
        """Extract features from one HWC uint8 RGB image within the given run timeout in milliseconds."""
        tensor = self.frame_tensor(frame_rgb)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except Exception:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise
        decoded = pyneat.decode_superpoint(outputs)
        if len(decoded) != 1:
            raise RuntimeError(f"expected one SuperPoint result, got {len(decoded)}")

        points = decoded[0]
        keypoints = points.keypoints.to_numpy(copy=True)
        scores = points.scores.to_numpy(copy=True)
        descriptors = points.descriptors.to_numpy(copy=True)

        count = len(keypoints)
        if count > self.top_k or descriptors.shape != (count, 256):
            raise RuntimeError(f"expected at most {self.top_k} descriptors of length 256, got {descriptors.shape}")

        if not ((keypoints >= 0) & (keypoints < self.IMAGE_SIZE)).all():
            raise RuntimeError("SuperPoint returned keypoints outside the 640x480 grid")

        if not np.isfinite(scores).all() or (np.diff(scores) > 0).any():
            raise RuntimeError("expected finite SuperPoint scores in descending order")

        if not np.allclose(np.linalg.norm(descriptors, axis=1), 1):
            raise RuntimeError("expected unit-length SuperPoint descriptors")

        for array in (keypoints, scores, descriptors):
            array.setflags(write=False)

        return Features(keypoints, scores, descriptors, self.IMAGE_SIZE)

    @classmethod
    def frame_tensor(cls, frame_rgb: np.ndarray) -> Any:
        """Prepare the 480x640x1 float32 tensor used by inference and the benchmark."""
        if frame_rgb.dtype != np.uint8 or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or not frame_rgb.size:
            raise ValueError(f"expected a nonempty HWC uint8 RGB frame, got {frame_rgb.shape} {frame_rgb.dtype}")

        # Match calibration's order and NTSC weights. Native RGB to GRAY8 keeps only red.
        resized = cv2.resize(frame_rgb, cls.IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        rgb = resized.astype(np.float32) / np.float32(255)
        gray = rgb @ np.array([0.2989, 0.5870, 0.1140], dtype=np.float32)

        # The trailing channel must have a dense stride even though it has length one.
        image = np.array(gray[:, :, None], order="C", copy=True)

        return pyneat.Tensor.from_numpy(image, copy=True)

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        """Find the single SuperPoint archive in the extracted package."""
        if not model_package_dir.is_dir():
            hint = ". Unzip the model package first" if model_package_dir.suffix.lower() == ".zip" else ""
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}{hint}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) == 1:
            mpk = mpks[0]
            # Build names contain no underscores. Match the entire model ID to distinguish SuperPoint Open.
            model_id, _, build = mpk.name.removesuffix("_mpk.tar.gz").rpartition("_")
            if model_id == "superpoint" and build and mpk.is_file():
                return mpk

        found = ", ".join(path.name for path in mpks) or "none"
        raise ValueError(f"expected one superpoint model MPK in {model_package_dir}, found {found}")


@dataclass(frozen=True, eq=False)
class Features:
    """Owned, read-only float32 arrays in descending score order, valid after the extractor closes.

    Attributes:
        keypoints: [N, 2] points in (x, y) model pixels. N can be zero.
        scores: [N] confidence scores.
        descriptors: [N, 256] unit vectors in keypoint order.
        image_size: Model grid (width, height) in pixels.
    """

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
    try:
        extractor = Superpoint(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with extractor:
        features = extractor.infer(frame_rgb)

    print(f"Keypoints: {len(features.keypoints)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
