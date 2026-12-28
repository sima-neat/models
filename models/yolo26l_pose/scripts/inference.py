"""Detect people and 17 COCO body keypoints in one image with YOLO26l-pose on a Modalix DevKit.

See docs/getting-started.md for setup and package commands.
"""

# Copied from models/yolo26n_pose/scripts/inference.py

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# The host baseline takes its decoder settings from this class without loading a DevKit model.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None

# The CLI prints only confident people. infer() returns every kept person, as COCO scoring needs.
DISPLAY_SCORE = 0.25
FILL = 114


class Yolo26lPose:
    """YOLO26l-pose person and keypoint detector on a Modalix DevKit."""

    INPUT_SIZE = 640
    KEYPOINTS = 17
    # Ultralytics' validation settings. The low threshold keeps low-confidence people for COCO precision-recall curves.
    TOP_K = 300
    SCORE_THRESHOLD = 0.001

    def __init__(
        self, model_package_dir: str | Path, *, max_frame_width: int = 1280, max_frame_height: int = 720
    ) -> None:
        if max_frame_width < 1 or max_frame_height < 1:
            raise ValueError(f"max frame size must be positive, got {max_frame_width}x{max_frame_height}")

        mpk = self._find_mpk(Path(model_package_dir))

        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height

        probe = pyneat.Model(str(mpk))
        self.uses_cpu_letterbox = probe.preprocess_requirements().output_dtype == "EVXX_BFLOAT16"
        del probe

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = self.INPUT_SIZE if self.uses_cpu_letterbox else max_frame_width
        options.preprocess.input_max_height = self.INPUT_SIZE if self.uses_cpu_letterbox else max_frame_height
        options.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        # The default mean 0 and stddev 1, marked explicit, turn normalization on: pixels / 255.
        options.preprocess.normalize.has_explicit_stats = True

        options.decode_type = pyneat.BoxDecodeType.YoloV26Pose
        options.top_k = self.TOP_K
        options.score_threshold = self.SCORE_THRESHOLD

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> Yolo26lPose:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, frame_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> PosePredictions:
        """Run one HWC uint8 RGB frame and return person boxes (N, 4) and 17 keypoints (N, 17, 3) in frame pixels."""
        tensor = self.frame_tensor(frame_rgb)
        # Neat sizes its preprocessing buffers to the frame capacity set in the constructor.
        height, width = frame_rgb.shape[:2]
        if width > self.max_frame_width or height > self.max_frame_height:
            raise ValueError(
                f"frame {width}x{height} exceeds the configured {self.max_frame_width}x{self.max_frame_height}"
            )

        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except BaseException:
            # A failed or interrupted run can leave the runner unusable, so the next call builds a new one.
            self.close()
            raise

        return self.people(outputs, width, height)

    def frame_tensor(self, frame_rgb: np.ndarray) -> Any:
        # A cast would turn a float frame scaled to [0, 1] into a black one, so only uint8 RGB is accepted.
        if frame_rgb.dtype != np.uint8 or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or 0 in frame_rgb.shape:
            raise ValueError(f"expected an HxWx3 uint8 RGB frame, got {frame_rgb.dtype} {list(frame_rgb.shape)}")

        if self.uses_cpu_letterbox and frame_rgb.shape[:2] != (self.INPUT_SIZE, self.INPUT_SIZE):
            frame_rgb = _letterbox(frame_rgb, self.INPUT_SIZE)

        # PyNeat rejects a read-only frame and a zero stride, and np.ascontiguousarray keeps both.
        if not frame_rgb.flags.writeable or frame_rgb.strides != (frame_rgb.shape[1] * 3, 3, 1):
            frame_rgb = frame_rgb.copy(order="C")

        return pyneat.Tensor.from_numpy(frame_rgb, copy=True, image_format=pyneat.PixelFormat.RGB)

    def people(self, outputs: list[Any], width: int, height: int) -> PosePredictions:
        # Rounding a box can move its far corner one pixel past the frame. Neat already clips the keypoints.
        clamp_to = (self.INPUT_SIZE, self.INPUT_SIZE) if self.uses_cpu_letterbox else (width, height)
        decoded = pyneat.decode_pose(outputs, clamp_to=clamp_to, strict=True)
        if len(decoded) != 1:
            raise RuntimeError(f"expected one pose result, got {len(decoded)}")

        boxes = decoded[0].boxes.to_numpy(copy=True)
        keypoints = decoded[0].keypoints.to_numpy(copy=True)
        if boxes.ndim != 2 or boxes.shape[1] != 6 or keypoints.shape != (len(boxes), self.KEYPOINTS, 3):
            raise RuntimeError(
                f"expected [N, 6] boxes with [N, {self.KEYPOINTS}, 3] keypoints, got {boxes.shape}, {keypoints.shape}"
            )

        if not (np.isfinite(boxes).all() and np.isfinite(keypoints).all()):
            raise RuntimeError("YOLO26l-pose returned non-finite people")

        if boxes[:, 5].any():
            raise RuntimeError("YOLO26l-pose returned a class other than person")

        if self.uses_cpu_letterbox and (width, height) != (self.INPUT_SIZE, self.INPUT_SIZE):
            gain, _, (left, top, _, _) = _letterbox_geometry(width, height, self.INPUT_SIZE)
            boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / gain, 0, width)
            boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / gain, 0, height)
            keypoints[:, :, 0] = np.clip((keypoints[:, :, 0] - left) / gain, 0, width)
            keypoints[:, :, 1] = np.clip((keypoints[:, :, 1] - top) / gain, 0, height)

        return PosePredictions(boxes=boxes[:, :4], scores=boxes[:, 4], keypoints=keypoints)

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks = sorted(path for path in model_package_dir.glob("*_mpk.tar.gz") if path.is_file())
        if len(mpks) != 1:
            found = ", ".join(path.name for path in mpks) or "none"
            raise ValueError(f"expected one *_mpk.tar.gz in {model_package_dir}, found {found}")

        return mpks[0]


@dataclass(frozen=True, eq=False)
class PosePredictions:
    """Detected people: float32 boxes (N, 4) [x1, y1, x2, y2], scores (N,), and keypoints (N, 17, 3) in frame pixels."""

    boxes: np.ndarray
    scores: np.ndarray
    keypoints: np.ndarray


def _letterbox_geometry(width: int, height: int, size: int) -> tuple[float, tuple[int, int], tuple[int, int, int, int]]:
    gain = min(size / height, size / width)
    resized = (max(1, round(width * gain)), max(1, round(height * gain)))
    pad_x, pad_y = (size - resized[0]) / 2, (size - resized[1]) / 2
    # The 0.1 offsets put an odd padding pixel on the right or bottom, as Ultralytics does.
    padding = (round(pad_x - 0.1), round(pad_y - 0.1), round(pad_x + 0.1), round(pad_y + 0.1))
    return gain, resized, padding


def _letterbox(image: np.ndarray, size: int) -> np.ndarray:
    height, width = image.shape[:2]
    _, resized, (left, top, right, bottom) = _letterbox_geometry(width, height, size)
    if resized != (width, height):
        image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(FILL, FILL, FILL))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="image file")
    args = parser.parse_args(argv)

    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise SystemExit(f"could not read image: {args.input}")

    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]

    try:
        model = Yolo26lPose(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        people = model.infer(image)

    shown = people.scores >= DISPLAY_SCORE
    for box, score, keypoints in zip(people.boxes[shown], people.scores[shown], people.keypoints[shown], strict=True):
        x1, y1, x2, y2 = box
        points = " ".join(f"{x:.1f},{y:.1f},{visibility:.2f}" for x, y, visibility in keypoints)
        print(f"score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}] keypoints={points}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
