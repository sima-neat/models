"""Detect faces and their five landmarks in one image with RetinaFace MobileNet 0.25 on a Modalix DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# The host baseline uses the detector's decoding and defaults without loading a DevKit model.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


class RetinafaceMobilenet_0_25:
    """Runs RetinaFace MobileNet 0.25 face detection on a Modalix DevKit. Neat has no decoder for its heads, so the
    class decodes them on the CPU."""

    MAX_SOURCE_SIDE = 4096  # Neat's largest source image. infer() shrinks a larger one first.

    IMAGE_SIZE = 640
    # Upstream subtracts this from each BGR pixel in [0, 255] and does not divide.
    BGR_MEAN = (104.0, 117.0, 123.0)

    # Each cell of a level predicts one face per anchor: squares of these sides, in input pixels, on its center.
    STRIDES = (8, 16, 32)
    ANCHOR_SIZES = ((16, 32), (64, 128), (256, 512))
    # Upstream trains center offsets and log sizes divided by these, so decoding multiplies by them.
    CENTER_SCALE, SIZE_SCALE = 0.1, 0.2
    # The values a head predicts for one anchor: five landmark points, a box, and background and face logits.
    LANDMARK_VALUES, BOX_VALUES, CLASS_VALUES = 10, 4, 2

    # Upstream's settings. Its WIDER FACE evaluation keeps every score above this threshold for the precision-recall
    # curve and runs NMS at this IoU. Its detect.py also takes only the best 5000 into NMS and returns the best 750,
    # which bounds the CPU work here.
    SCORE_THRESHOLD = 0.02
    TOP_K = 5000
    NMS_IOU_THRESHOLD = 0.4
    MAX_FACES = 750

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_frame_width: int = 1280,
        max_frame_height: int = 720,
        score_threshold: float = SCORE_THRESHOLD,
    ) -> None:
        if max_frame_width < 1:
            raise ValueError(f"max_frame_width must be a positive integer, got {max_frame_width!r}")

        if max_frame_height < 1:
            raise ValueError(f"max_frame_height must be a positive integer, got {max_frame_height!r}")

        if not 0 <= score_threshold < 1:
            raise ValueError(f"score_threshold must be at least 0 and below 1, got {score_threshold!r}")

        mpk = self._find_mpk(Path(model_package_dir))

        self.max_frame_width = min(max_frame_width, self.MAX_SOURCE_SIDE)
        self.max_frame_height = min(max_frame_height, self.MAX_SOURCE_SIDE)
        self.score_threshold = score_threshold

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = self.max_frame_width
        options.preprocess.input_max_height = self.max_frame_height
        # Neat's letterbox centers the image on its default gray 114, as calibration does.
        options.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        # RetinaFace takes BGR pixels from 0 to 255 minus its mean. Neat divides by 255 before the explicit
        # statistics, so a mean and a stddev that are both divided by 255 give the pixel minus the mean. It gets
        # the mean in RGB order here, on the assumption that it normalizes in the input frame's channel order. No
        # DevKit run has confirmed that order yet.
        options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.RGB
        options.preprocess.color_convert.output_format = pyneat.PreprocessColorFormat.BGR
        options.preprocess.normalize.mean = [value / 255 for value in reversed(self.BGR_MEAN)]
        options.preprocess.normalize.stddev = [1.0 / 255] * 3
        options.preprocess.normalize.has_explicit_stats = True

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> RetinafaceMobilenet_0_25:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, frame_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> np.ndarray:
        """Detect faces in an HWC uint8 RGB frame, returning owned float32 [N, 15] rows, best score first.

        Each row holds [x1, y1, x2, y2, score] and then x, y of the left eye, right eye, nose, left mouth corner
        and right mouth corner, as the image shows them, all in frame pixels.
        """
        tensor = self.frame_tensor(frame_rgb)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        height, width = frame_rgb.shape[:2]
        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
            return self.faces(outputs, width, height)
        except BaseException:
            # A failed run may leave the runner holding a frame, so the next call builds a fresh one.
            self.close()
            raise

    def frame_tensor(self, frame_rgb: np.ndarray) -> Any:
        if frame_rgb.dtype != np.uint8 or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or 0 in frame_rgb.shape:
            raise ValueError(f"expected an HWC uint8 RGB frame, got {frame_rgb.dtype} {frame_rgb.shape}")

        frame_rgb = self.fit_source(frame_rgb)
        height, width = frame_rgb.shape[:2]
        if width > self.max_frame_width or height > self.max_frame_height:
            raise ValueError(
                f"frame {width}x{height} exceeds the configured {self.max_frame_width}x{self.max_frame_height}"
            )

        # PyNeat rejects a read-only frame and a zero stride, and np.ascontiguousarray keeps both.
        if not frame_rgb.flags.writeable or frame_rgb.strides != (width * 3, 3, 1):
            frame_rgb = frame_rgb.copy(order="C")

        return pyneat.Tensor.from_numpy(frame_rgb, copy=True, image_format=pyneat.PixelFormat.RGB)

    def faces(self, outputs: list[Any], width: int, height: int) -> np.ndarray:
        """Decode the nine output tensors of one width x height frame into infer()'s rows."""
        if len(outputs) != len(self.STRIDES) * 3:
            raise RuntimeError(f"expected {len(self.STRIDES) * 3} output tensors, got {len(outputs)}")

        # The package returns a head as (1, columns, values, rows), and decode() reads (1, rows, columns, values).
        heads = [output.to_numpy(copy=True).transpose(0, 3, 1, 2) for output in outputs]
        rows = self.decode(heads, self.score_threshold)

        return self.restore(rows, width, height)

    @classmethod
    def fit_source(cls, frame: np.ndarray) -> np.ndarray:
        """Return the frame Neat receives: one above MAX_SOURCE_SIDE shrinks by the smallest whole factor."""
        height, width = frame.shape[:2]
        source_size = cls.source_size(width, height)
        if source_size == (width, height):
            return frame

        # Averaging whole blocks of pixels keeps the view, so the faces still map back to the original frame.
        return cv2.resize(frame, source_size, interpolation=cv2.INTER_AREA)

    @classmethod
    def source_size(cls, width: int, height: int) -> tuple[int, int]:
        factor = math.ceil(max(width, height) / cls.MAX_SOURCE_SIDE)

        return max(width // factor, 1), max(height // factor, 1)

    @classmethod
    def decode(cls, heads: list[np.ndarray], score_threshold: float = SCORE_THRESHOLD) -> np.ndarray:
        """Decode the heads into [N, 15] rows in pixels of the letterboxed input, best score first.

        heads holds landmarks, boxes and class logits in that order, each from stride 32 down to 8, and each as
        (1, rows, columns, values of the cell's two anchors).
        """
        levels = len(cls.STRIDES)
        joined = []
        for first, values in ((0, cls.LANDMARK_VALUES), (levels, cls.BOX_VALUES), (2 * levels, cls.CLASS_VALUES)):
            # Anchors run from the finest level to the coarsest, the reverse of the order the heads arrive in.
            flat = []
            for stride, head in zip(cls.STRIDES, reversed(heads[first : first + levels])):
                cells = cls.IMAGE_SIZE // stride
                expected = (1, cells, cells, len(cls.ANCHOR_SIZES[0]) * values)
                if head.shape != expected:
                    raise RuntimeError(f"expected a stride-{stride} head of shape {expected}, got {head.shape}")
                flat.append(head.reshape(-1, values))
            joined.append(np.concatenate(flat).astype(np.float64))

        landmarks, boxes, logits = joined
        if not all(np.isfinite(values).all() for values in joined):
            raise RuntimeError("RetinaFace MobileNet 0.25 returned non-finite outputs")

        # Softmax over background and face leaves the face probability.
        scores = 1 / (1 + np.exp(logits[:, 0] - logits[:, 1]))
        candidates = np.flatnonzero(scores > score_threshold)
        candidates = candidates[np.argsort(-scores[candidates], kind="stable")][: cls.TOP_K]

        anchors = cls._anchors()[candidates]
        centers, sizes = anchors[:, :2], anchors[:, 2:]
        box_centers = centers + boxes[candidates, :2] * cls.CENTER_SCALE * sizes
        box_sizes = sizes * np.exp(boxes[candidates, 2:] * cls.SIZE_SCALE)
        points = centers[:, None] + landmarks[candidates].reshape(-1, 5, 2) * cls.CENTER_SCALE * sizes[:, None]

        rows = np.column_stack(
            (box_centers - box_sizes / 2, box_centers + box_sizes / 2, scores[candidates], points.reshape(-1, 10))
        )
        kept = cls._nms(rows[:, :4])[: cls.MAX_FACES]

        return rows[kept].astype(np.float32)

    @classmethod
    def restore(cls, rows: np.ndarray, width: int, height: int) -> np.ndarray:
        """Map decode()'s rows from Neat's letterbox to pixels of the width x height frame."""
        # Neat letterboxes the frame fit_source() returns. It scales the longer side to IMAGE_SIZE, rounds the
        # shorter side up and centers the image, with an odd padding pixel on the right or bottom.
        source_width, source_height = cls.source_size(width, height)
        longest_side = max(source_width, source_height)
        # Integer division rounds up exactly, where a float product can land just above a whole number.
        resized_width = -(-source_width * cls.IMAGE_SIZE // longest_side)
        resized_height = -(-source_height * cls.IMAGE_SIZE // longest_side)
        left, top = (cls.IMAGE_SIZE - resized_width) // 2, (cls.IMAGE_SIZE - resized_height) // 2
        # Rounding up scales the shorter side slightly more than the longer one, so each axis has its own gain. Taking
        # it from the frame's own size also undoes fit_source()'s shrink.
        gain_x, gain_y = resized_width / width, resized_height / height

        # After the box corners and the score, the landmarks alternate x and y.
        x_columns = [0, 2, *range(5, rows.shape[1], 2)]
        y_columns = [1, 3, *range(6, rows.shape[1], 2)]
        restored = rows.copy()
        restored[:, x_columns] = (rows[:, x_columns] - left) / gain_x
        restored[:, y_columns] = (rows[:, y_columns] - top) / gain_y

        return restored

    @classmethod
    def _anchors(cls) -> np.ndarray:
        """Return every anchor as [center x, center y, width, height] in input pixels, finest level first."""
        levels = []
        for stride, sizes in zip(cls.STRIDES, cls.ANCHOR_SIZES):
            centers = (np.arange(cls.IMAGE_SIZE // stride) + 0.5) * stride
            y, x, size = np.meshgrid(centers, centers, np.array(sizes, np.float64), indexing="ij")
            levels.append(np.stack((x, y, size, size), axis=-1).reshape(-1, 4))

        return np.concatenate(levels)

    @classmethod
    def _nms(cls, boxes: np.ndarray) -> np.ndarray:
        """Return the indices greedy NMS keeps from boxes sorted best first."""
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        remaining = np.arange(len(boxes))
        kept = []
        while remaining.size:
            best, rest = remaining[0], remaining[1:]
            kept.append(best)

            overlap_size = np.minimum(boxes[best, 2:], boxes[rest, 2:]) - np.maximum(boxes[best, :2], boxes[rest, :2])
            overlap = overlap_size.clip(min=0).prod(axis=1)
            iou = overlap / (areas[best] + areas[rest] - overlap)
            remaining = rest[iou <= cls.NMS_IOU_THRESHOLD]

        return np.array(kept, dtype=np.int64)

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks = [path for path in sorted(model_package_dir.glob("*_mpk.tar.gz")) if path.is_file()]
        if len(mpks) != 1:
            raise ValueError(f"expected one *_mpk.tar.gz in {model_package_dir}, found {len(mpks)}")

        return mpks[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="one image file")
    args = parser.parse_args(argv)

    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise SystemExit(f"could not read image: {args.input}")

    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]

    try:
        detector = RetinafaceMobilenet_0_25(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with detector:
        faces = detector.infer(image)

    # Shown only: infer() also returns the low-scoring faces an evaluation needs.
    display_score = 0.6
    for x1, y1, x2, y2, score, *landmarks in faces[faces[:, 4] >= display_score]:
        points = " ".join(f"({x:.1f}, {y:.1f})" for x, y in zip(landmarks[::2], landmarks[1::2]))
        print(f"score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}] landmarks={points}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
