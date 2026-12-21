"""Run RF-DETR Medium object detection on a DevKit.

Activate the PyNeat environment and unzip the model package into rf_detr/. Then run

    python inference.py --model-package-dir rf_detr --input frame.jpg

Each detection lists the COCO category ID, confidence score and box corners in image pixels.
"""

# Copied from models/rf_detr_nano/scripts/inference.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# The FP32 baseline uses proposal selection and box decoding on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


class RfDetrMedium:
    """Runs a backbone and transformer decoder to detect objects in RGB frames."""

    # The decoder always takes this many proposals, whatever the detection limit.
    QUERY_COUNT = 300
    CLASSES = 91
    # The 91 logit slots keep the gaps in the COCO category IDs, so a slot index is its COCO category ID.
    UNUSED_CATEGORIES = (0, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83)
    # RF-DETR keeps this many highest-scoring box-class pairs before it drops unused categories and low scores.
    RANKED_PAIRS = 300
    # Keep low-confidence detections for COCO recall.
    SCORE_THRESHOLD = 0.001
    # Neat's DetrFocal BoxDecode returns integer corners, so a 65,536x65,536 virtual canvas preserves
    # exact BF16 coordinates in [0, 1] and rescales to any frame size without rebuilding the decoder runner.
    BOX_DECODE_CANVAS = 65_536

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_frame_width: int = 1280,
        max_frame_height: int = 720,
        top_k: int = RANKED_PAIRS,
        score_threshold: float = SCORE_THRESHOLD,
    ) -> None:
        """Configures both components from an extracted model package.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
            max_frame_width: Widest RGB frame the backbone accepts, in pixels.
            max_frame_height: Tallest RGB frame the backbone accepts, in pixels.
            top_k: Maximum valid detections returned per frame, from 1 to RANKED_PAIRS.
            score_threshold: Minimum confidence score kept, from 0 to 1.
        """
        for name, value in (("max_frame_width", max_frame_width), ("max_frame_height", max_frame_height)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

        self._validate_limits(top_k=top_k, score_threshold=score_threshold)
        backbone, decoder = self._find_mpks(Path(model_package_dir))

        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height
        self.top_k = top_k
        self.score_threshold = score_threshold

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = max_frame_width
        options.preprocess.input_max_height = max_frame_height
        options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        options.preprocess.preset = pyneat.NormalizePreset.ImageNet

        decoder_options = pyneat.ModelOptions()

        decoder_options.preprocess.kind = pyneat.InputKind.Tensor
        decoder_options.decode_type = pyneat.BoxDecodeType.DetrFocal
        decoder_options.num_classes = self.CLASSES
        decoder_options.top_k = self.RANKED_PAIRS
        decoder_options.score_threshold = 0.0
        decoder_options.boxdecode_original_width = self.BOX_DECODE_CANVAS
        decoder_options.boxdecode_original_height = self.BOX_DECODE_CANVAS
        decoder_options.boxdecode_resize_mode = pyneat.ResizeMode.Stretch

        self.backbone = pyneat.Model(str(backbone), options)
        self.decoder = pyneat.Model(str(decoder), decoder_options)

        self._backbone_runner: Any | None = None
        self._decoder_runner: Any | None = None

    def __enter__(self) -> RfDetrMedium:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Closes explicit runners while keeping self.backbone and self.decoder alive."""
        decoder, backbone = self._decoder_runner, self._backbone_runner
        self._decoder_runner = self._backbone_runner = None

        try:
            if decoder is not None:
                decoder.close()
        finally:
            if backbone is not None:
                backbone.close()

    def infer(self, frame_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> np.ndarray:
        """Runs one synchronous detection pass through backbone, CPU proposal selection, and decoder.

        Args:
            frame_rgb: HWC uint8 RGB image.
            timeout_ms: Per-component inference timeout in milliseconds.

        Returns:
            Owned float32 array of shape [N, 6] with rows [x1, y1, x2, y2, score, class_id] in frame pixels, where
            class_id is the COCO category ID.
        """
        tensor = self.frame_tensor(frame_rgb)
        # Neat sizes its preprocessing buffers to the frame capacity set in the constructor.
        height, width = frame_rgb.shape[:2]
        if width > self.max_frame_width or height > self.max_frame_height:
            raise ValueError(
                f"frame {width}x{height} exceeds the configured {self.max_frame_width}x{self.max_frame_height}"
            )

        try:
            if self._backbone_runner is None:
                self._backbone_runner = self.backbone.build([tensor])

            outputs = self._backbone_runner.run([tensor], timeout_ms=timeout_ms)

            decoder_inputs = self.decoder_inputs(outputs)
            if self._decoder_runner is None:
                self._decoder_runner = self.decoder.build(decoder_inputs)

            decoder_outputs = self._decoder_runner.run(decoder_inputs, timeout_ms=timeout_ms)

            return self.detections(decoder_outputs, width, height)
        except BaseException:
            # A failed run can leave a runner unusable, so the next call builds both again.
            self.close()
            raise

    def detections(self, outputs: list[Any], width: int, height: int) -> np.ndarray:
        """Read Neat's DetrFocal BoxDecode result, rescale to image pixels, and filter classes and scores."""
        decoded = pyneat.decode_bbox(outputs, strict=True)
        if len(decoded) != 1:
            raise RuntimeError(f"RF-DETR Medium decoder expected one detection tensor, got {len(decoded)}")

        boxes = decoded[0].to_numpy(copy=True)
        if boxes.ndim != 2 or boxes.shape[1] != 6:
            raise RuntimeError(f"expected detections with shape [N, 6], got {boxes.shape}")

        if not np.isfinite(boxes).all():
            raise ValueError("MPK output contains non-finite values")

        boxes = boxes.astype(np.float32, copy=False)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] * (width / self.BOX_DECODE_CANVAS), 0, width)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] * (height / self.BOX_DECODE_CANVAS), 0, height)

        labels = boxes[:, 5]
        if ((labels < 0) | (labels >= self.CLASSES) | (labels != np.floor(labels))).any():
            raise ValueError("RF-DETR Medium returned an invalid class index")

        valid_categories = ~np.isin(labels.astype(np.int64), self.UNUSED_CATEGORIES)
        above_threshold = boxes[:, 4] >= self.score_threshold
        non_empty = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])

        return boxes[valid_categories & above_threshold & non_empty][: self.top_k]

    @classmethod
    def decoder_inputs(cls, outputs: list[Any]) -> list[Any]:
        """Copy backbone features and selected proposals to the decoder's EV74 memory."""
        if len(outputs) != 3:
            raise RuntimeError(f"RF-DETR Medium backbone expected 3 outputs, got {len(outputs)}")

        features, scores, boxes = outputs
        decoder_features = features.cvu()

        proposals = cls.select_top_proposals(scores.to_numpy(), boxes.to_numpy())
        # The decoder can read the proposals after the backbone outputs are released.
        decoder_proposals = pyneat.Tensor.from_numpy(proposals, copy=True, memory=pyneat.TensorMemory.EV74)

        return [decoder_features, decoder_proposals]

    @staticmethod
    def frame_tensor(frame_rgb: np.ndarray) -> Any:
        """Copy an RGB frame to the memory the backbone reads."""
        # A cast would turn a float frame scaled to [0, 1] into a black one, so only uint8 RGB is accepted.
        if frame_rgb.dtype != np.uint8 or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or 0 in frame_rgb.shape:
            raise ValueError(f"expected an HxWx3 uint8 RGB frame, got {frame_rgb.dtype} {list(frame_rgb.shape)}")

        # PyNeat rejects a read-only frame and a zero stride, and np.ascontiguousarray keeps both.
        if not frame_rgb.flags.writeable or frame_rgb.strides != (frame_rgb.shape[1] * 3, 3, 1):
            frame_rgb = frame_rgb.copy(order="C")
        return pyneat.Tensor.from_numpy(
            frame_rgb,
            copy=True,
            image_format=pyneat.PixelFormat.RGB,
            memory=pyneat.TensorMemory.EV74,
        )

    @staticmethod
    def select_top_proposals(scores: np.ndarray, boxes: np.ndarray, count: int = QUERY_COUNT) -> np.ndarray:
        """Match calibration.select_top_proposals, breaking ties by the lower proposal index."""
        if scores.dtype != np.float32 or boxes.dtype != np.float32:
            raise ValueError(f"expected float32 proposal outputs, got {scores.dtype} and {boxes.dtype}")

        if scores.ndim != 2 or boxes.ndim != 3 or boxes.shape[2] != 4:
            raise ValueError(f"unexpected proposal shapes: scores={scores.shape}, boxes={boxes.shape}")

        if scores.shape != boxes.shape[:2]:
            raise ValueError(f"proposal count mismatch: scores={scores.shape}, boxes={boxes.shape}")

        if count < 1 or scores.shape[1] < count:
            raise ValueError(f"cannot select {count} proposals from {scores.shape[1]}")

        if not np.isfinite(scores).all() or not np.isfinite(boxes).all():
            raise ValueError("proposal scores and boxes must be finite")

        order = np.argsort(-scores, axis=1, kind="stable")[:, :count]

        return np.take_along_axis(boxes, order[..., None], axis=1)

    @classmethod
    def decode_boxes(
        cls,
        dets: np.ndarray,
        labels: np.ndarray,
        width: int,
        height: int,
        *,
        top_k: int = RANKED_PAIRS,
        score_threshold: float = SCORE_THRESHOLD,
    ) -> np.ndarray:
        """Decodes decoder outputs into float32 [N, 6] boxes in image pixels.

        Args:
            dets: Float32 normalized [cx, cy, w, h] array of shape (1, QUERY_COUNT, 4).
            labels: Float32 class logits of shape (1, QUERY_COUNT, CLASSES).
            width: Output image width in pixels.
            height: Output image height in pixels.
            top_k: Maximum valid detections from the RANKED_PAIRS highest-scoring box-class pairs.
            score_threshold: Minimum sigmoid score to keep.

        Returns:
            Float32 array of shape [N, 6] with rows [x1, y1, x2, y2, score, class_id], where class_id is the
            COCO category ID.

        Raises:
            ValueError: If detection limits, output shapes, data types or values are invalid.
        """
        cls._validate_limits(top_k=top_k, score_threshold=score_threshold)

        if dets.dtype != np.float32 or labels.dtype != np.float32:
            raise ValueError(f"expected float32 decoder outputs, got {dets.dtype} and {labels.dtype}")

        if dets.shape != (1, cls.QUERY_COUNT, 4) or labels.shape != (1, cls.QUERY_COUNT, cls.CLASSES):
            raise ValueError(f"unexpected decoder outputs: dets={dets.shape}, labels={labels.shape}")

        if not (np.isfinite(dets).all() and np.isfinite(labels).all()):
            raise ValueError("MPK output contains non-finite values")

        logits = np.clip(labels[0], -80, 80)
        scores = (1.0 / (1.0 + np.exp(-logits))).ravel()

        # RF-DETR ranks all pairs before dropping unused categories. Only valid detections count toward top_k.
        order = np.argsort(-scores, kind="stable")[: cls.RANKED_PAIRS]

        valid_categories = ~np.isin(order % cls.CLASSES, cls.UNUSED_CATEGORIES)
        above_threshold = scores[order] >= score_threshold
        order = order[valid_categories & above_threshold]

        cx, cy, w, h = dets[0, order // cls.CLASSES].T
        x1 = np.clip((cx - w / 2) * width, 0, width)
        y1 = np.clip((cy - h / 2) * height, 0, height)
        x2 = np.clip((cx + w / 2) * width, 0, width)
        y2 = np.clip((cy + h / 2) * height, 0, height)

        non_empty = (x2 > x1) & (y2 > y1)
        categories = (order % cls.CLASSES).astype(np.float32)
        boxes = np.stack([x1, y1, x2, y2, scores[order], categories], axis=1)

        return boxes[non_empty][:top_k]

    @classmethod
    def _validate_limits(cls, *, top_k: int, score_threshold: float) -> None:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= cls.RANKED_PAIRS:
            raise ValueError(f"top_k must be an integer from 1 to {cls.RANKED_PAIRS}, got {top_k!r}")

        if isinstance(score_threshold, bool) or not 0 <= score_threshold <= 1:
            raise ValueError(f"score_threshold must be between 0 and 1, got {score_threshold!r}")

    @staticmethod
    def _find_mpks(model_package_dir: Path) -> tuple[Path, Path]:
        """Find the backbone and decoder MPKs of one build, rejecting any other MPK in the package."""
        if not model_package_dir.is_dir():
            raise NotADirectoryError(
                f"expected the directory created by unzipping the model package: {model_package_dir}"
            )

        mpks: dict[str, Path] = {}
        builds = set()
        for path in sorted(model_package_dir.glob("*_mpk.tar.gz")):
            build, _, role = path.name.removesuffix("_mpk.tar.gz").rpartition("_")

            if (
                not path.is_file()
                or role not in ("backbone", "decoder")
                or not path.match(f"rf_detr_medium_?*_{role}_mpk.tar.gz")
            ):
                raise ValueError(f"not an RF-DETR Medium backbone or decoder MPK: {path}")

            if role in mpks:
                raise ValueError(f"more than one {role} MPK: {mpks[role]} and {path}")

            mpks[role] = path
            builds.add(build)

        for role in ("backbone", "decoder"):
            if role not in mpks:
                raise FileNotFoundError(
                    f"no {role} MPK named rf_detr_medium_<build>_{role}_mpk.tar.gz in {model_package_dir}"
                )

        if len(builds) > 1:
            raise ValueError(
                f"the backbone and decoder MPKs come from different builds: {mpks['backbone']}, {mpks['decoder']}"
            )

        return mpks["backbone"], mpks["decoder"]


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _print_detections(boxes: np.ndarray) -> None:
    for x1, y1, x2, y2, score, class_id in boxes:
        print(f"class={int(class_id)} score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="image to detect objects in")
    args = parser.parse_args(argv)

    # Catch a zipped package before decoding the image.
    if not args.model_package_dir.is_dir():
        parser.error(f"expected the directory created by unzipping the model package: {args.model_package_dir}")

    frame = _read_rgb(args.input)

    # Size the backbone's input buffer to this image.
    height, width = frame.shape[:2]
    try:
        detector = RfDetrMedium(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with detector:
        boxes = detector.infer(frame)
        _print_detections(boxes)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
