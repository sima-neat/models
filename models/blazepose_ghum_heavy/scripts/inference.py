"""Find the 33 body landmarks of one person in an image cropped around them with BlazePose GHUM Heavy 3D on a
Modalix DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# The host baseline decodes the ONNX outputs on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


@dataclass(frozen=True, eq=False)
class Pose:
    """One person's landmarks, in MediaPipe's PoseLandmark order."""

    # [33, 3] x and y in the input image's pixels, and z, the depth from the hips, in the scale of x.
    landmarks: np.ndarray
    # [33] probabilities that each landmark is visible and that it lies inside the image.
    visibility: np.ndarray
    presence: np.ndarray
    # [33, 3] x, y and z in metres from the center of the hips.
    world_landmarks: np.ndarray
    # The probability that the image holds a person.
    score: float
    # [256, 256] probabilities that each pixel of the resized image belongs to the person.
    segmentation: np.ndarray


class BlazeposeGhumHeavy:
    """Runs BlazePose GHUM Heavy 3D on an RGB image of one person, such as a detector's box widened into a square."""

    INPUT_SIZE = 256
    # Neat resizes images up to this wide and tall.
    MAX_SOURCE_SIDE = 4096
    # Identity holds 39 records of x, y, z, visibility logit and presence logit, and records 0 to 32 are the
    # landmarks. Then come the pose probability, the segmentation logits, one heatmap of logits per record, and 39
    # world x, y, z records.
    RECORDS = 39
    LANDMARKS = 33
    HEATMAP_SIZE = 64
    OUTPUT_SIZES = (RECORDS * 5, 1, INPUT_SIZE**2, HEATMAP_SIZE**2 * RECORDS, RECORDS * 3)
    # MediaPipe's landmark refinement (tensors_to_pose_landmarks_and_segmentation.pbtxt): a 7x7 window, used when its
    # highest probability reaches 0.5.
    REFINE_WINDOW = 7
    REFINE_CONFIDENCE = 0.5
    INFERENCE_TIMEOUT_MS = 120_000

    def __init__(
        self, model_package_dir: str | Path, *, max_image_width: int = 1280, max_image_height: int = 720
    ) -> None:
        for name, value in (("max_image_width", max_image_width), ("max_image_height", max_image_height)):
            if not 1 <= value <= self.MAX_SOURCE_SIDE:
                raise ValueError(f"{name} must be from 1 to {self.MAX_SOURCE_SIDE}, got {value!r}")

        mpk = self._find_mpk(Path(model_package_dir))
        self.max_image_width = max_image_width
        self.max_image_height = max_image_height

        options = pyneat.ModelOptions()

        # Neat stretches the image to 256x256 and scales its pixels to [0, 1].
        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = max_image_width
        options.preprocess.input_max_height = max_image_height
        options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        # The default mean 0 and stddev 1, marked explicit, turn normalization on: pixels / 255.
        options.preprocess.normalize.has_explicit_stats = True

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> BlazeposeGhumHeavy:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, image: np.ndarray, *, timeout_ms: int = INFERENCE_TIMEOUT_MS) -> Pose:
        """Find the landmarks in an HWC uint8 RGB image of one person."""
        tensor = self.image_tensor(image)
        height, width = image.shape[:2]

        try:
            if self._runner is None:
                self._runner = self.model.build([tensor])

            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except BaseException:
            # A failed or timed-out run may leave work on the runner, so the next call builds a fresh one.
            self.close()
            raise

        return self.pose([output.to_numpy(copy=True) for output in outputs], width, height)

    def image_tensor(self, image: np.ndarray) -> Any:
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError(f"expected a nonempty HWC uint8 RGB image, got {image.dtype} {image.shape}")

        # Neat sizes its preprocessing buffers to the image limit set in the constructor.
        height, width = image.shape[:2]
        if width > self.max_image_width or height > self.max_image_height:
            raise ValueError(
                f"image {width}x{height} exceeds the configured {self.max_image_width}x{self.max_image_height}"
            )

        # A copy, because PyNeat rejects a read-only or strided view.
        return pyneat.Tensor.from_numpy(image.copy(), copy=True, image_format=pyneat.PixelFormat.RGB)

    @classmethod
    def pose(cls, outputs: Sequence[np.ndarray], width: int, height: int) -> Pose:
        """Decode the five outputs for an image of width x height pixels, as MediaPipe does."""
        if tuple(output.size for output in outputs) != cls.OUTPUT_SIZES:
            raise RuntimeError(f"unexpected model outputs: {[output.shape for output in outputs]}")
        if not all(np.isfinite(output).all() for output in outputs):
            raise RuntimeError("model output contains non-finite values")

        landmarks, score, segmentation, heatmap, world = outputs
        records = landmarks.reshape(cls.RECORDS, 5)[: cls.LANDMARKS].astype(np.float64)
        cls._refine(records, heatmap.reshape(cls.HEATMAP_SIZE, cls.HEATMAP_SIZE, cls.RECORDS))
        scale = np.array([width, height, width]) / cls.INPUT_SIZE

        return Pose(
            landmarks=records[:, :3] * scale,
            visibility=_sigmoid(records[:, 3]),
            presence=_sigmoid(records[:, 4]),
            world_landmarks=world.reshape(cls.RECORDS, 3)[: cls.LANDMARKS].astype(np.float64),
            score=score.item(),
            segmentation=_sigmoid(segmentation.reshape(cls.INPUT_SIZE, cls.INPUT_SIZE)),
        )

    @classmethod
    def _refine(cls, records: np.ndarray, heatmap: np.ndarray) -> None:
        """Move each landmark's x and y to the probability-weighted mean of its heatmap around them."""
        stride = cls.INPUT_SIZE / cls.HEATMAP_SIZE
        reach = cls.REFINE_WINDOW // 2

        for index, record in enumerate(records):
            column, row = int(record[0] / stride), int(record[1] / stride)
            # A landmark outside the image keeps its position.
            if not (0 <= column < cls.HEATMAP_SIZE and 0 <= row < cls.HEATMAP_SIZE):
                continue

            top, left = max(0, row - reach), max(0, column - reach)
            weights = _sigmoid(heatmap[top : row + reach + 1, left : column + reach + 1, index])
            if weights.max() < cls.REFINE_CONFIDENCE:
                continue

            rows, columns = np.indices(weights.shape)
            record[0] = (left + np.average(columns, weights=weights)) * stride
            record[1] = (top + np.average(rows, weights=weights)) * stride

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks = sorted(path for path in model_package_dir.glob("*_mpk.tar.gz") if path.is_file())
        if len(mpks) != 1:
            found = ", ".join(path.name for path in mpks) or "none"
            raise ValueError(f"expected one *_mpk.tar.gz in {model_package_dir}, found {found}")

        return mpks[0]


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    # Bound the exponent so a large negative logit cannot overflow float32.
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="one image file cropped around one person")
    args = parser.parse_args(argv)

    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise SystemExit(f"could not read image: {args.input}")

    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Size the input buffer to this image.
    height, width = image.shape[:2]

    try:
        model = BlazeposeGhumHeavy(args.model_package_dir, max_image_width=width, max_image_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        pose = model.infer(image)

    print(f"pose score={pose.score:.3f}")
    for index, ((x, y, z), visibility) in enumerate(zip(pose.landmarks, pose.visibility, strict=True)):
        print(f"landmark={index} x={x:.1f} y={y:.1f} z={z:.1f} visibility={visibility:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
