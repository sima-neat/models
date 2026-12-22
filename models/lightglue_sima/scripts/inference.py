"""Match SuperPoint Open keypoints between two images with LightGlue SiMa on a DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pyneat

# Only the two-image CLI needs the extractor. Prepared features work without it.
try:
    import cv2

    from models.superpoint_open.scripts.inference import SuperpointOpen
except ModuleNotFoundError as error:
    if error.name not in {"cv2", "models"} and not (error.name or "").startswith("models."):
        raise
    SuperpointOpen = None


class LightglueSima:
    """Match SuperPoint Open features with the LightGlue SiMa model."""

    KEYPOINTS = 512
    IMAGE_SIZE = (640, 480)
    MATCH_THRESHOLD = 0.1  # LightGlue's filter threshold, as in calibration.py.
    # The weights were tuned for MagicLeapDemoV1's descriptors at this SuperPoint Open score threshold. The profile's
    # own 0.015 can leave an image short of 512 keypoints.
    SCORE_THRESHOLD = 0.0005
    # This checkpoint's rotary position weights, identical to calibration.KEYPOINT_PROJECTION.
    KEYPOINT_PROJECTION = np.asarray(
        [
            (0.08318950235843658, 0.6774044632911682),
            (0.2920153737068176, -1.3349378108978271),
            (-0.17980918288230896, 0.3783778250217438),
            (-1.7823086977005005, 0.07210353016853333),
            (4.744513988494873, 0.04180072993040085),
            (-0.6157473921775818, -0.5543196201324463),
            (0.5716578364372253, -0.7401420474052429),
            (0.9733695387840271, 0.8295098543167114),
            (-0.2004658728837967, 0.27083060145378113),
            (1.287962794303894, -1.4621189832687378),
            (-0.19961653649806976, 2.511103630065918),
            (-1.2951748371124268, -1.531430959701538),
            (-0.019307244569063187, -0.262973815202713),
            (-0.5902109146118164, -3.9794089794158936),
            (0.4916444718837738, -0.07793774455785751),
            (-2.10978627204895, -1.044113278388977),
            (-0.7042346000671387, 1.3306858539581299),
            (0.2637191712856293, -0.06063549965620041),
            (0.08325491845607758, -0.4559934139251709),
            (-1.1780943870544434, -1.8275517225265503),
            (-0.24958890676498413, -0.008069454692304134),
            (-2.4558589458465576, 3.657297372817993),
            (-1.3794723749160767, 0.7489506602287292),
            (0.3159292936325073, -1.082567572593689),
            (-1.5829063653945923, -0.0016104200622066855),
            (0.510277271270752, 2.450988292694092),
            (-1.1056272983551025, 0.18773646652698517),
            (0.26688459515571594, -0.5642189383506775),
            (-0.6180219054222107, 0.06329232454299927),
            (-0.3679959177970886, 1.752336859703064),
            (0.5551366806030273, 1.0927859544754028),
            (0.462662011384964, 0.6437541842460632),
        ],
        np.float32,
    )

    def __init__(self, model_package_dir: str | Path) -> None:
        mpk = self._find_mpk(Path(model_package_dir))
        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Tensor
        options.preprocess.resize.enable = pyneat.AutoFlag.Off
        options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
        options.preprocess.normalize.enable = pyneat.AutoFlag.Off

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> LightglueSima:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, features_a: _Features, features_b: _Features, *, timeout_ms: int = 120_000) -> Matches:
        """Match two sets of 512 SuperPoint Open features (640x480, MagicLeapDemoV1) and return mutual matches."""
        tensors = self.input_tensors(features_a, features_b)
        if self._runner is None:
            self._runner = self.model.build(tensors)

        try:
            outputs = self._runner.run(tensors, timeout_ms=timeout_ms)
        except BaseException:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise

        if len(outputs) != 1:
            raise RuntimeError(f"expected one LightGlue assignment tensor, got {len(outputs)}")

        return self._matches(outputs[0].to_numpy(copy=True))

    @classmethod
    def input_tensors(cls, features_a: _Features, features_b: _Features) -> list[pyneat.Tensor]:
        center = np.asarray(cls.IMAGE_SIZE) / 2
        scale = max(center)
        tensors = []

        for image, features in (("A", features_a), ("B", features_b)):
            cls._validate_features(image, features)

            normalized = (features.keypoints - center) / scale
            phases = normalized.astype(np.float32) @ cls.KEYPOINT_PROJECTION.T
            rotation = np.concatenate([np.cos(phases), np.sin(phases)], axis=1)
            encoding = np.repeat(rotation, 2, axis=1)

            for values in (encoding, features.descriptors):
                # Copy after adding the batch and height axes so PyNeat sees no zero strides.
                array = values[None, None].copy()
                tensors.append(pyneat.Tensor.from_numpy(array, copy=True, memory=pyneat.TensorMemory.EV74))

        return tensors

    @classmethod
    def _validate_features(cls, image: str, features: _Features) -> None:
        if features.image_size != cls.IMAGE_SIZE:
            raise ValueError(f"image {image}: expected image_size {cls.IMAGE_SIZE}, got {features.image_size}")

        points, descriptors = features.keypoints, features.descriptors
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(f"image {image}: expected keypoints [N, 2], got {points.shape}")

        if len(points) != cls.KEYPOINTS:
            raise ValueError(f"image {image} has {len(points)} keypoints, LightGlue requires exactly {cls.KEYPOINTS}")

        if not ((points >= 0) & (points < cls.IMAGE_SIZE)).all():
            raise ValueError(f"image {image}: expected keypoints inside the {cls.IMAGE_SIZE} grid")

        if descriptors.shape != (cls.KEYPOINTS, 256) or descriptors.dtype != np.float32:
            raise ValueError(
                f"image {image}: expected float32 descriptors [{cls.KEYPOINTS}, 256], "
                f"got {descriptors.dtype} {descriptors.shape}"
            )

        if not np.isfinite(descriptors).all():
            raise ValueError(f"image {image}: expected finite descriptors")

    @classmethod
    def _matches(cls, assignment: np.ndarray) -> Matches:
        if assignment.dtype != np.float32 or assignment.size != cls.KEYPOINTS**2:
            raise RuntimeError(
                f"expected a float32 LightGlue assignment for {cls.KEYPOINTS} points per image, "
                f"got {assignment.dtype} {assignment.shape}"
            )

        if not np.isfinite(assignment).all():
            raise RuntimeError("LightGlue returned a non-finite assignment")

        assignment = assignment.reshape(cls.KEYPOINTS, cls.KEYPOINTS)
        best_b = assignment.argmax(axis=1)
        # Read each column contiguously when looking up the reverse matches.
        best_a = np.ascontiguousarray(assignment.T).argmax(axis=1)
        rows = np.arange(cls.KEYPOINTS)
        scores = assignment[rows, best_b]
        keep = (best_a[best_b] == rows) & (scores > cls.MATCH_THRESHOLD)

        indices = np.stack([rows[keep], best_b[keep]], axis=1)
        scores = scores[keep]

        return Matches(indices, scores)

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) != 1:
            raise ValueError(f"expected one *_mpk.tar.gz in {model_package_dir}, found {len(mpks)}")

        return mpks[0]


class _Features(Protocol):
    @property
    def image_size(self) -> tuple[int, int]: ...

    @property
    def keypoints(self) -> np.ndarray: ...

    @property
    def descriptors(self) -> np.ndarray: ...


@dataclass(frozen=True, eq=False)
class Features:
    """Prepared keypoints and descriptors for callers with precomputed features."""

    keypoints: np.ndarray
    descriptors: np.ndarray
    image_size: tuple[int, int]


@dataclass(frozen=True, eq=False)
class Matches:
    """Mutual matches: int [M, 2] keypoint index pairs in images A and B, and float32 [M] scores."""

    indices: np.ndarray
    scores: np.ndarray


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir",
        type=Path,
        required=True,
        nargs=2,
        metavar=("SUPERPOINT_OPEN", "LIGHTGLUE_SIMA"),
        help="directories of the extracted SuperPoint Open and LightGlue SiMa packages",
    )
    parser.add_argument(
        "--input", type=Path, required=True, nargs=2, metavar=("A", "B"), help="two image files to match"
    )
    args = parser.parse_args(argv)

    if SuperpointOpen is None:
        parser.error("the two-image example requires OpenCV and models.superpoint_open.scripts.inference")

    extractor_dir, matcher_dir = args.model_package_dir
    images = []
    for path in args.input:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise SystemExit(f"could not read image: {path}")
        images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    image_a, image_b = images
    # One extractor takes both images, so its limits cover the larger width and the larger height.
    max_frame_width = max(image_a.shape[1], image_b.shape[1])
    max_frame_height = max(image_a.shape[0], image_b.shape[0])

    try:
        with SuperpointOpen(
            extractor_dir,
            top_k=LightglueSima.KEYPOINTS,
            profile=pyneat.SuperPointProfile.MagicLeapDemoV1,
            score_threshold=LightglueSima.SCORE_THRESHOLD,
            max_frame_width=max_frame_width,
            max_frame_height=max_frame_height,
        ) as extractor:
            features_a = extractor.infer(image_a)
            features_b = extractor.infer(image_b)

        with LightglueSima(matcher_dir) as matcher:
            matches = matcher.infer(features_a, features_b)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"matches={len(matches.indices)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
