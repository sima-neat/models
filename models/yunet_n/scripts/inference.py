"""Find faces and five landmarks per face in one image with YuNet-n on a Modalix DevKit.

See docs/getting-started.md for setup and package commands.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# The host baseline takes the decoder from this class without loading a DevKit model.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


@dataclass(frozen=True, eq=False)
class Faces:
    """Faces best first: boxes as [x, y, width, height] (N, 4), scores (N,) and five [x, y] landmarks (N, 5, 2)."""

    boxes: np.ndarray
    scores: np.ndarray
    landmarks: np.ndarray


class YunetN:
    """YuNet-n face detector: Neat letterboxes the image, and the CPU decodes the 12 raw head maps."""

    INPUT_SIZE = 640
    STRIDES = (8, 16, 32)
    # Each head's channels, in the MPK's output order: face and object scores, box offsets, five landmarks as (x, y).
    HEADS = {"cls": 1, "obj": 1, "bbox": 4, "kps": 10}
    # OpenCV Zoo's YuNet evaluation settings: score threshold, NMS IoU and the most faces kept per image.
    SCORE_THRESHOLD = 0.3
    NMS_THRESHOLD = 0.45
    TOP_K = 5000
    # Neat resizes images up to this wide and tall. frame_tensor() shrinks a larger one first.
    MAX_SOURCE_SIDE = 4096

    def __init__(
        self, model_package_dir: str | Path, *, max_frame_width: int = 1280, max_frame_height: int = 720
    ) -> None:
        for name, value in (("max_frame_width", max_frame_width), ("max_frame_height", max_frame_height)):
            if not 1 <= value <= self.MAX_SOURCE_SIDE:
                raise ValueError(f"{name} must be from 1 to {self.MAX_SOURCE_SIDE}, got {value!r}")

        mpk = self._find_mpk(Path(model_package_dir))

        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = max_frame_width
        options.preprocess.input_max_height = max_frame_height
        options.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        # Zero padding, as OpenCV's FaceDetectorYN pads its input.
        options.preprocess.resize.pad_value = 0
        options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.RGB
        options.preprocess.color_convert.output_format = pyneat.PreprocessColorFormat.BGR
        # Neat computes (pixel / 255 - mean) / stddev, so the default mean 0 and a stddev of 1/255 keep YuNet's raw
        # pixel values from 0 to 255.
        options.preprocess.normalize.stddev = [1.0 / 255] * 3
        options.preprocess.normalize.has_explicit_stats = True

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> YunetN:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, frame_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> Faces:
        """Run one HWC uint8 RGB frame and return its faces in frame pixels."""
        tensor = self.frame_tensor(frame_rgb)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except BaseException:
            # A failed or interrupted run can leave the runner unusable, so the next call builds a new one.
            self.close()
            raise

        height, width = frame_rgb.shape[:2]
        return self.faces(outputs, width, height)

    def frame_tensor(self, frame_rgb: np.ndarray) -> Any:
        # A cast would turn a float frame scaled to [0, 1] into a black one, so only uint8 RGB is accepted.
        if frame_rgb.dtype != np.uint8 or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or 0 in frame_rgb.shape:
            raise ValueError(f"expected an HxWx3 uint8 RGB frame, got {frame_rgb.dtype} {list(frame_rgb.shape)}")

        width, height = self.source_size(frame_rgb.shape[1], frame_rgb.shape[0])
        if (height, width) != frame_rgb.shape[:2]:
            # Averaging whole blocks of pixels keeps the view and stays close to resizing the original once.
            frame_rgb = cv2.resize(frame_rgb, (width, height), interpolation=cv2.INTER_AREA)

        # Neat sizes its preprocessing buffers to the frame capacity set in the constructor.
        if width > self.max_frame_width or height > self.max_frame_height:
            raise ValueError(
                f"frame {width}x{height} exceeds the configured {self.max_frame_width}x{self.max_frame_height}"
            )

        # PyNeat rejects a read-only frame and a zero stride, and np.ascontiguousarray keeps both.
        if not frame_rgb.flags.writeable or frame_rgb.strides != (width * 3, 3, 1):
            frame_rgb = frame_rgb.copy(order="C")

        return pyneat.Tensor.from_numpy(frame_rgb, copy=True, image_format=pyneat.PixelFormat.RGB)

    def faces(self, outputs: Sequence[Any], width: int, height: int) -> Faces:
        """Decode the MPK's head maps and map the faces back through Neat's letterbox to the width x height frame."""
        faces = self.decode([output.to_numpy(copy=True) for output in outputs])

        # Neat letterboxes the frame as frame_tensor() hands it over. It scales the longer side to INPUT_SIZE, rounds
        # the shorter side up and centers the image, with an odd padding pixel on the right or bottom.
        source_width, source_height = self.source_size(width, height)
        longest = max(source_width, source_height)
        resized_width, resized_height = (
            -(-side * self.INPUT_SIZE // longest) for side in (source_width, source_height)
        )
        left, top = (self.INPUT_SIZE - resized_width) // 2, (self.INPUT_SIZE - resized_height) // 2
        # Rounding the shorter side up scales it slightly more than the longer one, so each axis has its own gain.
        gain = (resized_width / source_width, resized_height / source_height)
        faces = self.unletterbox(faces, gain, left, top)

        # Undo frame_tensor()'s shrink of a frame over MAX_SOURCE_SIDE on each axis.
        scale = np.array([width / source_width, height / source_height])
        return Faces(faces.boxes * np.tile(scale, 2), faces.scores, faces.landmarks * scale)

    @classmethod
    def source_size(cls, width: int, height: int) -> tuple[int, int]:
        """The size frame_tensor() hands Neat: a frame over MAX_SOURCE_SIDE shrinks by the smallest whole factor."""
        factor = -(-max(width, height) // cls.MAX_SOURCE_SIDE)
        return max(width // factor, 1), max(height // factor, 1)

    @classmethod
    def decode(cls, heads: Sequence[np.ndarray]) -> Faces:
        """Decode the 12 channels-last head maps as FaceDetectorYN does, into faces in model-input pixels after NMS.

        One difference: FaceDetectorYN truncates the boxes to whole pixels before NMS, and this NMS compares them
        unrounded, so a face whose overlap with a better one is close to the NMS threshold can be kept or dropped
        differently.
        """
        if len(heads) != len(cls.HEADS) * len(cls.STRIDES):
            raise RuntimeError(f"expected {len(cls.HEADS) * len(cls.STRIDES)} head maps, got {len(heads)}")

        maps = {}
        names = [(head, stride) for head in cls.HEADS for stride in cls.STRIDES]
        for (head, stride), output in zip(names, heads, strict=True):
            cell_count, channels = (cls.INPUT_SIZE // stride) ** 2, cls.HEADS[head]
            array = np.asarray(output, dtype=np.float32)
            if array.size != cell_count * channels or array.shape[-1] != channels:
                raise RuntimeError(f"unexpected {head}_{stride} shape {array.shape}")
            if not np.isfinite(array).all():
                raise RuntimeError(f"{head}_{stride} contains non-finite values")
            maps[head, stride] = array.reshape(cell_count, channels)

        boxes, scores, landmarks = [], [], []
        for stride in cls.STRIDES:
            grid = cls.INPUT_SIZE // stride
            cells = np.arange(grid * grid)
            column, row = (cells % grid).astype(np.float32), (cells // grid).astype(np.float32)
            # The face score is the geometric mean of the clipped class and objectness probabilities.
            score = np.sqrt(np.clip(maps["cls", stride][:, 0], 0, 1) * np.clip(maps["obj", stride][:, 0], 0, 1))
            offsets, points = maps["bbox", stride], maps["kps", stride].reshape(-1, 5, 2)
            width, height = np.exp(offsets[:, 2]) * stride, np.exp(offsets[:, 3]) * stride
            centre_x, centre_y = (column + offsets[:, 0]) * stride, (row + offsets[:, 1]) * stride
            boxes.append(np.stack([centre_x - width / 2, centre_y - height / 2, width, height], axis=1))
            scores.append(score)
            landmarks.append((points + np.stack([column, row], axis=1)[:, None, :]) * stride)
        boxes, scores, landmarks = np.concatenate(boxes), np.concatenate(scores), np.concatenate(landmarks)

        # NMSBoxes keeps the boxes above the score threshold, best first.
        keep = cv2.dnn.NMSBoxes(
            boxes.tolist(), scores.tolist(), cls.SCORE_THRESHOLD, cls.NMS_THRESHOLD, top_k=cls.TOP_K
        )
        keep = np.asarray(keep, dtype=int).reshape(-1)

        return Faces(boxes[keep], scores[keep], landmarks[keep])

    @staticmethod
    def unletterbox(faces: Faces, gain: float | tuple[float, float], left: int, top: int) -> Faces:
        """Map faces from a letterbox that scaled the image by gain, one for both axes or (x, y), and padded it left
        and top, to image pixels."""
        offset = np.array([left, top], dtype=np.float64)
        boxes = faces.boxes.astype(np.float64)
        boxes[:, :2] = (boxes[:, :2] - offset) / gain
        boxes[:, 2:] /= gain

        return Faces(boxes, faces.scores, (faces.landmarks.astype(np.float64) - offset) / gain)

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
    parser.add_argument("--input", type=Path, required=True, help="path to one input image")
    args = parser.parse_args(argv)

    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise SystemExit(f"could not read image: {args.input}")

    frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Size Neat's input buffer to this image as frame_tensor() hands it over.
    width, height = YunetN.source_size(frame.shape[1], frame.shape[0])

    try:
        detector = YunetN(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with detector:
        faces = detector.infer(frame)

    for (x, y, box_width, box_height), score, landmarks in zip(faces.boxes, faces.scores, faces.landmarks, strict=True):
        points = ", ".join(f"[{point_x:.1f}, {point_y:.1f}]" for point_x, point_y in landmarks)
        print(f"score={score:.3f} box=[{x:.1f}, {y:.1f}, {box_width:.1f}, {box_height:.1f}] landmarks=[{points}]")
    print(f"{len(faces.scores)} face(s)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
