r"""Count matches between two images with SuperPoint and SuperGlue Outdoor on a Modalix DevKit.

Neither license permits downloading the packages, so compile both models with their compile.py. Copy the model/
folder each writes to the DevKit: build/superpoint/w8a8/model/ as superpoint/ and
build/superglue_outdoor/w8a8_mixed/model/ as superglue_outdoor/. Keep both scripts at models/<id>/scripts/inference.py
and activate the PyNeat environment. From the directory above models/, run

    python -m models.superglue_outdoor.scripts.inference \
        --model-package-dir ./superpoint ./superglue_outdoor --input image_a.jpg image_b.jpg

Both images must yield 512 keypoints.
"""

# Copied from models/lightglue_sima/scripts/inference.py

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

# The FP32 baseline uses the matcher's CPU decoder without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None

# Only the two-image CLI needs the extractor. Prepared features work without it.
try:
    from models.superpoint.scripts.inference import Superpoint
except ModuleNotFoundError as error:
    if error.name not in {"pyneat", "models"} and not (error.name or "").startswith("models."):
        raise
    Superpoint = None


class SuperglueOutdoor:
    """Match SuperPoint features with the SuperGlue Outdoor model."""

    KEYPOINTS = 512
    IMAGE_SIZE = (640, 480)
    DESCRIPTOR_SIZE = 256
    # SuperGlue's match_pairs.py evaluation settings.
    SINKHORN_ITERATIONS = 20
    MATCH_THRESHOLD = 0.2
    INPUTS = ("keypoints0", "scores0", "descriptors0", "keypoints1", "scores1", "descriptors1")

    def __init__(self, model_package_dir: str | Path) -> None:
        """Load the matcher from the directory created by unzipping the SuperGlue Outdoor package."""
        mpk = self._find_mpk(Path(model_package_dir))
        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Tensor
        options.preprocess.resize.enable = pyneat.AutoFlag.Off
        options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
        options.preprocess.normalize.enable = pyneat.AutoFlag.Off

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> SuperglueOutdoor:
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
                (640, 480), keypoints [512, 2] in (x, y) pixels of that grid, float32 scores
                [512] and aligned float32 unit descriptors [512, 256].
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
            raise RuntimeError(f"expected one SuperGlue couplings tensor, got {len(outputs)}")

        # Neat can drop the unit height from the channels-last couplings.
        output = outputs[0].to_numpy(copy=True)
        size = self.KEYPOINTS + 1
        shapes = ((1, 1, size, size), (1, size, size))
        if output.shape not in shapes or output.dtype != np.float32:
            raise RuntimeError(
                f"expected float32 SuperGlue couplings of shape {shapes[0]} or {shapes[1]}, "
                f"got {output.dtype} {output.shape}"
            )

        if not np.isfinite(output).all():
            raise RuntimeError("SuperGlue returned non-finite couplings")

        return self.sinkhorn_matches(output.reshape(size, size))

    @classmethod
    def input_tensors(cls, features_a: _Features, features_b: _Features) -> list[Any]:
        """Copy the six channels-last inputs into Neat tensors in model order."""
        inputs = cls.matcher_inputs(features_a, features_b)
        return [pyneat.Tensor.from_numpy(value, copy=True) for value in inputs]

    @classmethod
    def matcher_inputs(cls, features_a: _Features, features_b: _Features) -> list[np.ndarray]:
        """Center both images' keypoints and divide by 0.7 times the longer side, as in SuperGlue."""
        size = np.asarray(cls.IMAGE_SIZE, dtype=np.float64)
        inputs = []
        for image, features in (("A", features_a), ("B", features_b)):
            cls._validate_features(image, features)
            normalized = (features.keypoints - size / 2) / (size.max() * 0.7)

            for values in (normalized, features.scores, features.descriptors):
                # SuperPoint returns read-only arrays. PyNeat needs writable input for DLPack.
                shaped = values.reshape(1, 1, cls.KEYPOINTS, -1)
                inputs.append(np.array(shaped, dtype=np.float32, order="C", copy=True))

        return inputs

    @classmethod
    def _validate_features(cls, image: str, features: _Features) -> None:
        if features.image_size != cls.IMAGE_SIZE:
            raise ValueError(f"image {image}: expected image_size {cls.IMAGE_SIZE}, got {features.image_size}")

        points = features.keypoints
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(f"image {image}: expected keypoints [N, 2], got {points.shape}")

        if len(points) != cls.KEYPOINTS:
            raise ValueError(f"image {image} has {len(points)} keypoints, SuperGlue requires exactly {cls.KEYPOINTS}")

        if not ((points >= 0) & (points < cls.IMAGE_SIZE)).all():
            raise ValueError(f"image {image}: expected keypoints inside the {cls.IMAGE_SIZE} grid")

        for name, shape in (("scores", (cls.KEYPOINTS,)), ("descriptors", (cls.KEYPOINTS, cls.DESCRIPTOR_SIZE))):
            values = getattr(features, name, None)
            if not isinstance(values, np.ndarray) or values.shape != shape or values.dtype != np.float32:
                found = f"{values.dtype} {values.shape}" if isinstance(values, np.ndarray) else type(values).__name__
                raise ValueError(f"image {image}: expected float32 {name} {shape}, got {found}")

            if not np.isfinite(values).all():
                raise ValueError(f"image {image}: expected finite {name}")

    @classmethod
    def sinkhorn_matches(cls, couplings: np.ndarray) -> Matches:
        """Extract mutual matches from couplings with a final unmatched row and column.

        Linear-domain Sinkhorn uses one exponential and float32 matrix-vector products.
        If a row or column underflows, repeat the iterations in log space.
        """
        rows, columns = couplings.shape[0] - 1, couplings.shape[1] - 1
        scale = rows + columns
        mu = np.full(rows + 1, 1.0 / scale, dtype=np.float32)
        mu[-1] = columns / scale
        nu = np.full(columns + 1, 1.0 / scale, dtype=np.float32)
        nu[-1] = rows / scale

        cost = np.asarray(couplings, dtype=np.float32)
        kernel = cv2.exp(cost - cost.max())
        kernel_t = np.ascontiguousarray(kernel.T)
        u, v = np.ones(rows + 1, dtype=np.float32), np.ones(columns + 1, dtype=np.float32)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            for _ in range(cls.SINKHORN_ITERATIONS):
                u = mu / (kernel @ v)
                v = nu / (kernel_t @ u)

        if np.all(np.isfinite(u)) and np.all(np.isfinite(v)) and np.all(u > 0) and np.all(v > 0):
            # A row's factor u cannot change its best column. Likewise for a column's factor v.
            by_row = kernel[:-1, :-1] * v[None, :-1]
            best_b = by_row.argmax(1)
            best_a = (kernel_t[:-1, :-1] * u[None, :-1]).argmax(1)
            scores = by_row[np.arange(rows), best_b] * u[:-1] * scale
        else:
            inner = cls._log_sinkhorn(couplings)[:-1, :-1]
            best_b, best_a = inner.argmax(1), inner.argmax(0)
            scores = np.exp(inner.max(1))

        keep = (best_a[best_b] == np.arange(rows)) & (scores > cls.MATCH_THRESHOLD)
        indices = np.stack([np.flatnonzero(keep), best_b[keep]], axis=1)
        scores = scores[keep].astype(np.float32, copy=False)
        indices.flags.writeable = scores.flags.writeable = False

        return Matches(indices, scores)

    @classmethod
    def _log_sinkhorn(cls, couplings: np.ndarray) -> np.ndarray:
        def logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
            top = values.max(axis=axis, keepdims=True)
            return (top + np.log(np.exp(values - top).sum(axis=axis, keepdims=True))).squeeze(axis)

        rows, columns = couplings.shape[0] - 1, couplings.shape[1] - 1
        normalization = -np.log(rows + columns)
        log_mu = np.concatenate([np.full(rows, normalization), [np.log(columns) + normalization]])
        log_nu = np.concatenate([np.full(columns, normalization), [np.log(rows) + normalization]])
        cost = np.asarray(couplings, dtype=np.float64)

        u, v = np.zeros_like(log_mu), np.zeros_like(log_nu)
        for _ in range(cls.SINKHORN_ITERATIONS):
            u = log_mu - logsumexp(cost + v[None, :], axis=1)
            v = log_nu - logsumexp(cost + u[:, None], axis=0)

        return cost + u[:, None] + v[None, :] - normalization

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) == 1 and mpks[0].is_file() and mpks[0].match("superglue_outdoor_?*_mpk.tar.gz"):
            return mpks[0]

        found = ", ".join(path.name for path in mpks) or "none"
        raise ValueError(f"expected one superglue_outdoor model MPK in {model_package_dir}, found {found}")


class _Features(Protocol):
    @property
    def image_size(self) -> tuple[int, int]: ...

    @property
    def keypoints(self) -> np.ndarray: ...

    @property
    def scores(self) -> np.ndarray: ...

    @property
    def descriptors(self) -> np.ndarray: ...


@dataclass(frozen=True, eq=False)
class Features:
    """Prepared SuperPoint keypoints, scores and descriptors for callers with precomputed features."""

    keypoints: np.ndarray
    scores: np.ndarray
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
        "--model-package-dir", type=Path, required=True, nargs=2, metavar=("SUPERPOINT", "SUPERGLUE_OUTDOOR")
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
            top_k=SuperglueOutdoor.KEYPOINTS,
            profile=pyneat.SuperPointProfile.LightGlueV1,
            max_frame_width=max_frame_width,
            max_frame_height=max_frame_height,
        ) as extractor:
            features_a = extractor.infer(image_a)
            features_b = extractor.infer(image_b)

        with SuperglueOutdoor(matcher_dir) as matcher:
            matches = matcher.infer(features_a, features_b)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"matches={len(matches.indices)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
