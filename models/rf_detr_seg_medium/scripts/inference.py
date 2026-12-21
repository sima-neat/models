"""Run RF-DETR Seg Medium instance segmentation on a DevKit.

Activate the PyNeat environment and unzip the model package into rf_detr_seg/. Then run

    python inference.py --model-package-dir rf_detr_seg --input frame.jpg

Each detection lists the COCO category ID, confidence score, box corners in image pixels and foreground mask pixels.
"""

# Copied from models/rf_detr_seg_nano/scripts/inference.py

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# The FP32 baseline uses the proposal selection and mask decoding on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


class RfDetrSegMedium:
    """Runs a backbone and mask decoder to segment objects in RGB images.

    Attributes:
        backbone: Configured pyneat.Model that resizes and normalizes an RGB image before the backbone runs.
        decoder: Configured pyneat.Model taking backbone features and top proposals to output boxes, logits and masks.
        top_k: Maximum valid detections returned per image, from 1 to RANKED_PAIRS.
        score_threshold: Minimum confidence score kept, from 0 to 1.
    """

    # Same as surgery.IMAGE_SIZE, surgery.QUERY_COUNT, surgery.CLASS_COUNT and surgery.MASK_SIZE.
    IMAGE_SIZE = 432
    MAX_SOURCE_SIDE = 4096  # Neat's largest source image. infer() shrinks a larger one first.
    # Antialiased bilinear downsampling stays fast up to a 4x horizontal reduction. Wider inputs block-average first.
    MAX_ANTIALIASED_WIDTH = 4 * IMAGE_SIZE
    # The decoder always takes this many proposals, whatever the detection limit.
    QUERY_COUNT = 200
    CLASSES = 91
    # The 91 logit slots keep the gaps in the COCO category IDs, so a slot index is its COCO category ID.
    UNUSED_CATEGORIES = (0, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83)
    # The model keeps this many highest-scoring box-class pairs before dropping unused categories and low scores.
    RANKED_PAIRS = 200
    MASK_SIZE = IMAGE_SIZE // 4
    # Resize kept mask logits in bounded chunks to cap float32 working memory on large frames.
    MASK_CHUNK = 32
    INFERENCE_TIMEOUT_MS = 120_000

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        max_frame_width: int = 1280,
        max_frame_height: int = 720,
        top_k: int = RANKED_PAIRS,
        # Keep low-confidence detections for COCO recall.
        score_threshold: float = 0.001,
    ) -> None:
        """Configures both components from an extracted model package.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
            max_frame_width: Widest RGB image, in pixels, that infer() accepts.
            max_frame_height: Tallest RGB image, in pixels, that infer() accepts.
            top_k: Maximum valid detections returned per image, from 1 to RANKED_PAIRS.
            score_threshold: Minimum confidence score kept, from 0 to 1.
        """
        self._validate_dimensions(max_frame_width=max_frame_width, max_frame_height=max_frame_height)
        self._validate_limits(top_k=top_k, score_threshold=score_threshold)
        backbone, decoder = self._find_mpks(Path(model_package_dir))

        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height
        self.top_k = top_k
        self.score_threshold = score_threshold

        options = pyneat.ModelOptions()

        options.preprocess.kind = pyneat.InputKind.Image
        options.preprocess.input_max_width = min(max_frame_width, self.MAX_SOURCE_SIDE, self.MAX_ANTIALIASED_WIDTH)
        options.preprocess.input_max_height = min(max_frame_height, self.MAX_SOURCE_SIDE)
        # RF-DETR Seg's transform stretches to the input size with an antialiased bilinear filter.
        options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        options.preprocess.resize.enable = pyneat.AutoFlag.On
        options.preprocess.resize.interpolation = pyneat.ResizeInterpolation.BilinearAntialiased
        options.preprocess.preset = pyneat.NormalizePreset.ImageNet

        self.backbone = pyneat.Model(str(backbone), options)
        self.decoder = pyneat.Model(str(decoder))

        self._backbone_runner: Any | None = None
        self._decoder_runner: Any | None = None

    def __enter__(self) -> RfDetrSegMedium:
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

    def infer(self, image: np.ndarray, *, timeout_ms: int = INFERENCE_TIMEOUT_MS) -> SegPredictions:
        """Runs one synchronous instance segmentation pass through backbone, CPU proposal selection, and decoder.

        Args:
            image: HWC uint8 RGB image that fits the maximum frame size.
            timeout_ms: Per-component inference timeout in milliseconds.

        Returns:
            Owned SegPredictions with boxes and masks in source image pixels, sorted by descending score.
        """
        tensor = self.frame_tensor(image)
        height, width = image.shape[:2]

        try:
            if self._backbone_runner is None:
                self._backbone_runner = self.backbone.build([tensor])

            backbone_outputs = self._backbone_runner.run([tensor], timeout_ms=timeout_ms)

            decoder_inputs = self.decoder_inputs(backbone_outputs)
            if self._decoder_runner is None:
                self._decoder_runner = self.decoder.build(decoder_inputs)

            decoder_outputs = self._decoder_runner.run(decoder_inputs, timeout_ms=timeout_ms)

            return self.predictions(decoder_outputs, width, height)
        except BaseException:
            # A failed run can leave a runner unusable, so the next call builds both again.
            self.close()
            raise

    def box_predictions(
        self, outputs: list[Any], width: int, height: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Decode one image's boxes, scores, category IDs and query indices without resizing masks."""
        if len(outputs) != 3:
            raise RuntimeError(f"RF-DETR Seg Medium decoder expected 3 outputs, got {len(outputs)}")

        dets, labels, _ = (output.to_numpy(copy=False) for output in outputs)

        return self.decode_boxes(
            dets,
            labels,
            width,
            height,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
        )

    def predictions(self, outputs: list[Any], width: int, height: int) -> SegPredictions:
        """Decode one image's decoder outputs into the predictions infer() returns, with this model's limits."""
        if len(outputs) != 3:
            raise RuntimeError(f"RF-DETR Seg Medium decoder expected 3 outputs, got {len(outputs)}")

        dets, labels, masks = (output.to_numpy(copy=False) for output in outputs)
        # The MPK returns mask logits channels-last: [1, height, width, query].
        if masks.ndim != 4 or masks.shape[0] != 1:
            raise ValueError(f"unexpected mask logits: {masks.shape}")

        return self.decode(
            dets,
            labels,
            masks[0],
            width,
            height,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
        )

    def frame_tensor(self, image: np.ndarray) -> Any:
        """Copy an HWC uint8 RGB image to the memory the backbone reads."""
        # A cast would turn a float image scaled to [0, 1] into a black one, so only uint8 RGB is accepted.
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or 0 in image.shape:
            raise ValueError(f"expected an HxWx3 uint8 RGB image, got {image.dtype} {list(image.shape)}")

        height, width = image.shape[:2]
        if width > self.max_frame_width or height > self.max_frame_height:
            raise ValueError(
                f"image {width}x{height} exceeds the configured {self.max_frame_width}x{self.max_frame_height}"
            )

        # Averaging whole blocks of pixels keeps the view and stays close to resizing the original once.
        factor_h = math.ceil(height / self.MAX_SOURCE_SIDE)
        factor_w = max(factor_h, math.ceil(width / min(self.MAX_SOURCE_SIDE, self.MAX_ANTIALIASED_WIDTH)))
        if factor_w > 1 or factor_h > 1:
            width, height = max(width // factor_w, 1), max(height // factor_h, 1)
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

        # PyNeat rejects a read-only image and a zero stride, and np.ascontiguousarray keeps both.
        if not image.flags.writeable or image.strides != (width * 3, 3, 1):
            image = image.copy(order="C")

        return pyneat.Tensor.from_numpy(
            image,
            copy=True,
            image_format=pyneat.PixelFormat.RGB,
            memory=pyneat.TensorMemory.EV74,
        )

    @classmethod
    def decoder_inputs(cls, outputs: list[Any]) -> list[Any]:
        """Copy backbone features and selected proposals to the decoder's EV74 memory."""
        if len(outputs) != 3:
            raise RuntimeError(f"RF-DETR Seg Medium backbone expected 3 outputs, got {len(outputs)}")

        features, scores, boxes = outputs
        decoder_features = features.cvu()

        proposals = cls.select_top_proposals(scores.to_numpy(), boxes.to_numpy())
        # The decoder can read the proposals after the backbone outputs are released.
        decoder_proposals = pyneat.Tensor.from_numpy(proposals, copy=True, memory=pyneat.TensorMemory.EV74)

        return [decoder_features, decoder_proposals]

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
        score_threshold: float = 0.001,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Decode boxes, scores, category IDs and query indices from decoder outputs, without resizing masks."""
        cls._validate_dimensions(width=width, height=height)
        cls._validate_limits(top_k=top_k, score_threshold=score_threshold)

        if dets.dtype != np.float32 or labels.dtype != np.float32:
            raise ValueError(f"expected float32 box and label outputs, got dets={dets.dtype}, labels={labels.dtype}")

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
        order = order[valid_categories & above_threshold][:top_k]

        queries = order // cls.CLASSES
        cx, cy, w, h = dets[0, queries].T
        x1 = np.clip((cx - w / 2) * width, 0, width)
        y1 = np.clip((cy - h / 2) * height, 0, height)
        x2 = np.clip((cx + w / 2) * width, 0, width)
        y2 = np.clip((cy + h / 2) * height, 0, height)

        boxes = np.stack([x1, y1, x2, y2], axis=1)

        return (
            _owned(boxes, np.float32),
            _owned(scores[order], np.float32),
            _owned(order % cls.CLASSES, np.int64),
            queries,
        )

    @classmethod
    def restore_masks(cls, masks: np.ndarray, queries: np.ndarray, width: int, height: int) -> np.ndarray:
        """Resize the selected queries' mask logits to source resolution and threshold them to boolean masks."""
        cls._validate_dimensions(width=width, height=height)

        if masks.dtype != np.float32:
            raise ValueError(f"expected float32 mask logits, got masks={masks.dtype}")

        if masks.shape != (cls.MASK_SIZE, cls.MASK_SIZE, cls.QUERY_COUNT):
            raise ValueError(f"unexpected mask logits: {masks.shape}")

        if not np.isfinite(masks).all():
            raise ValueError("MPK output contains non-finite values")

        unique_queries, inverse = np.unique(queries, return_inverse=True)
        unique_masks = np.empty((len(unique_queries), height, width), dtype=bool)
        for start in range(0, len(unique_queries), cls.MASK_CHUNK):
            chunk = unique_queries[start : start + cls.MASK_CHUNK]
            chunk_logits = np.ascontiguousarray(masks[:, :, chunk])
            # cv2.resize matches upstream's bilinear F.interpolate (align_corners=False) and drops a single channel.
            resized = cv2.resize(chunk_logits, (width, height), interpolation=cv2.INTER_LINEAR)
            unique_masks[start : start + len(chunk)] = resized.reshape(height, width, len(chunk)).transpose(2, 0, 1) > 0

        return _owned(unique_masks[inverse], bool)

    @classmethod
    def decode(
        cls,
        dets: np.ndarray,
        labels: np.ndarray,
        masks: np.ndarray,
        width: int,
        height: int,
        *,
        top_k: int = RANKED_PAIRS,
        score_threshold: float = 0.001,
    ) -> SegPredictions:
        """Decodes decoder outputs into owned boxes, scores, category IDs and source-resolution masks.

        Args:
            dets: Float32 normalized [cx, cy, w, h] array of shape (1, QUERY_COUNT, 4).
            labels: Float32 class logits of shape (1, QUERY_COUNT, CLASSES).
            masks: Float32 mask logits of shape (MASK_SIZE, MASK_SIZE, QUERY_COUNT).
            width: Source frame width in pixels.
            height: Source frame height in pixels.
            top_k: Maximum valid detections from the RANKED_PAIRS highest-scoring box-class pairs.
            score_threshold: Minimum sigmoid score to keep.

        Returns:
            Owned SegPredictions with read-only arrays in source frame pixel coordinates.

        Raises:
            ValueError: If limits, dimensions, output shapes, data types or values are invalid.
        """
        boxes, scores, category_ids, queries = cls.decode_boxes(
            dets, labels, width, height, top_k=top_k, score_threshold=score_threshold
        )
        instance_masks = cls.restore_masks(masks, queries, width, height)

        return SegPredictions(boxes=boxes, scores=scores, category_ids=category_ids, masks=instance_masks)

    @staticmethod
    def _validate_dimensions(**dimensions: int) -> None:
        for name, value in dimensions.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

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
                or not path.match(f"rf_detr_seg_medium_?*_{role}_mpk.tar.gz")
            ):
                raise ValueError(f"not an RF-DETR Seg Medium backbone or decoder MPK: {path}")

            if role in mpks:
                raise ValueError(f"more than one {role} MPK: {mpks[role]} and {path}")

            mpks[role] = path
            builds.add(build)

        for role in ("backbone", "decoder"):
            if role not in mpks:
                raise FileNotFoundError(
                    f"no {role} MPK named rf_detr_seg_medium_<build>_{role}_mpk.tar.gz in {model_package_dir}"
                )

        if len(builds) > 1:
            raise ValueError(
                f"the backbone and decoder MPKs come from different builds: {mpks['backbone']}, {mpks['decoder']}"
            )

        return mpks["backbone"], mpks["decoder"]


@dataclass(frozen=True, eq=False)
class SegPredictions:
    """Instances in one frame, descending by score. Every array is owned and read-only.

    Attributes:
        boxes: Float32 array of shape (N, 4) with [x1, y1, x2, y2] in source frame pixels, clipped to the frame.
        scores: Float32 array of shape (N,) with class confidence scores in [0, 1].
        category_ids: Int64 array of shape (N,) with sparse COCO category IDs from 1 to 90.
        masks: Bool array of shape (N, height, width) with per-instance masks at source frame resolution.
    """

    boxes: np.ndarray
    scores: np.ndarray
    category_ids: np.ndarray
    masks: np.ndarray

    def __post_init__(self) -> None:
        if self.masks.ndim != 3:
            raise ValueError(f"masks: expected (N, height, width), got {self.masks.shape}")

        count = len(self.scores)
        expected = {
            "boxes": ((count, 4), np.float32),
            "scores": ((count,), np.float32),
            "category_ids": ((count,), np.int64),
            "masks": ((count, *self.masks.shape[1:]), np.bool_),
        }
        for field in fields(self):
            array = getattr(self, field.name)
            shape, dtype = expected[field.name]
            if array.shape != shape or array.dtype != dtype or array.flags.writeable:
                raise ValueError(
                    f"{field.name}: expected read-only {np.dtype(dtype)} {shape}, "
                    f"got {array.dtype} {array.shape} (writeable={array.flags.writeable})"
                )


def _owned(values: np.ndarray, dtype: Any) -> np.ndarray:
    array = np.array(values, dtype=dtype, order="C", copy=True)
    array.setflags(write=False)
    return array


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _print_predictions(predictions: SegPredictions) -> None:
    for box, score, category_id, mask in zip(
        predictions.boxes, predictions.scores, predictions.category_ids, predictions.masks, strict=True
    ):
        x1, y1, x2, y2 = box
        print(
            f"class={int(category_id)} score={float(score):.3f} "
            f"box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}] mask_pixels={int(mask.sum())}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="image to segment objects in")
    args = parser.parse_args(argv)

    # Catch a zipped package before decoding the image.
    if not args.model_package_dir.is_dir():
        parser.error(f"expected the directory created by unzipping the model package: {args.model_package_dir}")

    image = _read_rgb(args.input)

    # Size the backbone's input buffer to this image.
    height, width = image.shape[:2]
    try:
        segmenter = RfDetrSegMedium(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with segmenter:
        predictions = segmenter.infer(image)
        _print_predictions(predictions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
