r"""Count matches between two images with SuperPoint and LightGlue SuperPoint on a Modalix DevKit.

Unzip the LightGlue SuperPoint package into lightglue_superpoint/. SuperPoint's license does not permit downloading
its package, so compile it with models/superpoint/scripts/compile.py and copy the model/ folder it writes,
build/superpoint/w8a8/model/, to the DevKit as superpoint/. Keep both scripts at models/<id>/scripts/inference.py
and activate the PyNeat environment. From the directory above models/, run

    python -m models.lightglue_superpoint.scripts.inference \
        --model-package-dir ./superpoint ./lightglue_superpoint --input image_a.jpg image_b.jpg

Both images must yield 512 keypoints.
"""

# Copied from models/lightglue_sima/scripts/inference.py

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

    from models.superpoint.scripts.inference import Superpoint
except ModuleNotFoundError as error:
    if error.name not in {"cv2", "models"} and not (error.name or "").startswith("models."):
        raise
    Superpoint = None


class LightglueSuperpoint:
    """Match SuperPoint features with the LightGlue SuperPoint model."""

    KEYPOINTS = 512
    IMAGE_SIZE = (640, 480)
    MATCH_THRESHOLD = 0.1  # LightGlue's filter threshold, as in calibration.py.
    # This checkpoint's rotary position weights, identical to calibration.KEYPOINT_PROJECTION.
    KEYPOINT_PROJECTION = np.asarray(
        [
            (0.07869736105203629, 0.6576962471008301),
            (0.30121079087257385, -1.3067657947540283),
            (-0.17319072782993317, 0.3640412390232086),
            (-1.8221570253372192, 0.07125379890203476),
            (4.831599235534668, 0.024766402319073677),
            (-0.6115880608558655, -0.5418711304664612),
            (0.5497006177902222, -0.7080969214439392),
            (0.9728097915649414, 0.8288111686706543),
            (-0.18647703528404236, 0.2699703872203827),
            (1.3076542615890503, -1.4809051752090454),
            (-0.19871585071086884, 2.5542619228363037),
            (-1.342088222503662, -1.5769871473312378),
            (-0.023420853540301323, -0.2613159120082855),
            (-0.5988006591796875, -4.0408616065979),
            (0.4600417912006378, -0.07377243041992188),
            (-2.12711763381958, -1.0835118293762207),
            (-0.6925885677337646, 1.3105987310409546),
            (0.25808796286582947, -0.06581223011016846),
            (0.09479046612977982, -0.44248539209365845),
            (-1.2112597227096558, -1.857155680656433),
            (-0.24696263670921326, -0.0016804899787530303),
            (-2.5080809593200684, 3.7625091075897217),
            (-1.390500783920288, 0.7762705087661743),
            (0.3077039122581482, -1.0518392324447632),
            (-1.6019573211669922, -0.010330487042665482),
            (0.5500544309616089, 2.5014572143554688),
            (-1.0771361589431763, 0.19658993184566498),
            (0.25206997990608215, -0.5227173566818237),
            (-0.5797532200813293, 0.07100092619657516),
            (-0.36304882168769836, 1.7311886548995972),
            (0.554409921169281, 1.0818008184432983),
            (0.4458959400653839, 0.6291354298591614),
        ],
        np.float32,
    )

    def __init__(self, model_package_dir: str | Path) -> None:
        """Load the matcher from the directory created by unzipping the LightGlue SuperPoint package."""
        mpk = self._find_mpk(Path(model_package_dir))
        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Tensor
        options.preprocess.resize.enable = pyneat.AutoFlag.Off
        options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
        options.preprocess.normalize.enable = pyneat.AutoFlag.Off

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> LightglueSuperpoint:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the runner and keep the configured model available for benchmarking."""
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, features_a: _Features, features_b: _Features, *, timeout_ms: int = 120_000) -> Matches:
        """Match one pair of images synchronously.

        Args:
            features_a: SuperPoint features with the LightGlueV1 profile. Supply image_size
                (640, 480), keypoints [512, 2] in (x, y) pixels of that grid and aligned float32
                unit descriptors [512, 256]. Keypoint scores are unused.
            features_b: The same fields for the second image.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            Owned matches that survive later calls and close().
        """
        tensors = self.input_tensors(features_a, features_b)
        if self._runner is None:
            self._runner = self.model.build(tensors)

        try:
            outputs = self._runner.run(tensors, timeout_ms=timeout_ms)
        except Exception:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise
        if len(outputs) != 1:
            raise RuntimeError(f"expected one LightGlue assignment tensor, got {len(outputs)}")

        return self._matches(outputs[0].to_numpy(copy=True))

    @classmethod
    def input_tensors(cls, features_a: _Features, features_b: _Features) -> list[pyneat.Tensor]:
        """Encode both images and copy the four inputs into EV74 memory in model order."""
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
        indices.flags.writeable = scores.flags.writeable = False

        return Matches(indices, scores)

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) == 1 and mpks[0].is_file() and mpks[0].match("lightglue_superpoint_?*_mpk.tar.gz"):
            return mpks[0]

        found = ", ".join(path.name for path in mpks) or "none"
        raise ValueError(f"expected one lightglue_superpoint model MPK in {model_package_dir}, found {found}")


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
    """Read-only mutual matches, possibly empty.

    Attributes:
        indices: Integer [M, 2] zero-based keypoint indices in images A and B respectively.
        scores: Float32 [M] assignment scores in the same order.
    """

    indices: np.ndarray
    scores: np.ndarray


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, nargs=2, metavar=("SUPERPOINT", "LIGHTGLUE_SUPERPOINT")
    )
    parser.add_argument("--input", type=Path, required=True, nargs=2, metavar=("A", "B"))
    args = parser.parse_args(argv)

    if Superpoint is None:
        parser.error("the two-image example requires OpenCV and models.superpoint.scripts.inference")

    extractor_dir, matcher_dir = args.model_package_dir
    image_a, image_b = map(_read_rgb, args.input)
    # One extractor takes both images, so its limits cover the larger width and the larger height.
    max_frame_width = max(image_a.shape[1], image_b.shape[1])
    max_frame_height = max(image_a.shape[0], image_b.shape[0])

    try:
        with Superpoint(
            extractor_dir,
            top_k=LightglueSuperpoint.KEYPOINTS,
            profile=pyneat.SuperPointProfile.LightGlueV1,
            max_frame_width=max_frame_width,
            max_frame_height=max_frame_height,
        ) as extractor:
            features_a = extractor.infer(image_a)
            features_b = extractor.infer(image_b)

        with LightglueSuperpoint(matcher_dir) as matcher:
            matches = matcher.infer(features_a, features_b)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"matches={len(matches.indices)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
