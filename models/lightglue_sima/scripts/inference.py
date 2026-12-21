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
    # This checkpoint's rotary position weights, identical to calibration.KEYPOINT_PROJECTION.
    KEYPOINT_PROJECTION = np.asarray(
        [
            (0.08307889848947525, 0.6770283579826355),
            (0.2924787104129791, -1.3345770835876465),
            (-0.17946763336658478, 0.37767863273620605),
            (-1.7804465293884277, 0.07290418446063995),
            (4.742271423339844, 0.04192909598350525),
            (-0.6150603294372559, -0.5539425015449524),
            (0.5707460641860962, -0.7389596700668335),
            (0.9712687134742737, 0.8281457424163818),
            (-0.20030216872692108, 0.2707810401916504),
            (1.2877042293548584, -1.461321234703064),
            (-0.2000124603509903, 2.509951591491699),
            (-1.294079303741455, -1.5296883583068848),
            (-0.018846875056624413, -0.263503760099411),
            (-0.5892465114593506, -3.978750228881836),
            (0.49129796028137207, -0.07836726307868958),
            (-2.107447862625122, -1.0425682067871094),
            (-0.7036137580871582, 1.3292676210403442),
            (0.2631824016571045, -0.06064942106604576),
            (0.08348358422517776, -0.45580562949180603),
            (-1.1755945682525635, -1.8248131275177002),
            (-0.24868594110012054, -0.008024108596146107),
            (-2.459657907485962, 3.6622157096862793),
            (-1.3779256343841553, 0.7491772770881653),
            (0.3156913220882416, -1.0809308290481567),
            (-1.581107258796692, -0.0007915684836916625),
            (0.5096097588539124, 2.4500083923339844),
            (-1.1046662330627441, 0.18838819861412048),
            (0.2666403651237488, -0.5631975531578064),
            (-0.6159634590148926, 0.0634341761469841),
            (-0.3680385649204254, 1.75062894821167),
            (0.5529704093933105, 1.0911672115325928),
            (0.4611802399158478, 0.6424494981765747),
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
        """Match two sets of 512 SuperPoint Open features (640x480, LightGlueV1 profile) and return mutual matches."""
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
            profile=pyneat.SuperPointProfile.LightGlueV1,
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
