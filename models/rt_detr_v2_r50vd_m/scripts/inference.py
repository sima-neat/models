"""Run RT-DETRv2 R50vd-m object detection on a Modalix DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

# Copied from models/rt_detr_v2_r50vd/scripts/inference.py
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# The FP32 baseline uses query selection and constants on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


class RtDetrV2R50vdM:
    """Runs RT-DETRv2 R50vd-m backbone, CPU query selection, transformer decoder and CPU box decoding on RGB frames."""

    # Neat resizes images up to this wide and tall.
    MAX_SOURCE_SIDE = 4096
    # The backbone returns one feature map per stride and scores one proposal per map cell. The decoder takes the best
    # QUERY_COUNT proposals.
    IMAGE_SIZE = 640
    MAP_SIDES = (80, 40, 20)
    QUERY_COUNT = 300
    QUERY_WIDTH = 256
    CLASSES = 80
    MAX_DETECTIONS = 300
    # Class index i is the i-th COCO category ID in ascending order. COCO leaves the listed IDs unused.
    CATEGORY_IDS = tuple(
        category for category in range(1, 91) if category not in (12, 26, 29, 30, 45, 66, 68, 69, 71, 83)
    )
    # The anchor logits, and the bound that keeps a reference inside them, as in the reference implementation.
    ANCHOR_SIZE = 0.05
    ANCHOR_MARGIN = 0.01
    REFERENCE_BOUND = 11.512925

    def __init__(
        self, model_package_dir: str | Path, *, max_frame_width: int = 1280, max_frame_height: int = 720
    ) -> None:
        for name, value in (("max_frame_width", max_frame_width), ("max_frame_height", max_frame_height)):
            if not 1 <= value <= self.MAX_SOURCE_SIDE:
                raise ValueError(f"{name} must be from 1 to {self.MAX_SOURCE_SIDE}, got {value!r}")

        backbone, decoder = self._find_mpks(Path(model_package_dir))

        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height

        backbone_options = pyneat.ModelOptions()

        backbone_options.preprocess.kind = pyneat.InputKind.Image
        backbone_options.preprocess.input_max_width = max_frame_width
        backbone_options.preprocess.input_max_height = max_frame_height
        backbone_options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        backbone_options.preprocess.resize.enable = pyneat.AutoFlag.On
        # RT-DETRv2 expects RGB scaled to [0, 1], with no ImageNet mean or std. The default mean 0 and stddev 1,
        # marked explicit, turn normalization on: pixels / 255.
        backbone_options.preprocess.normalize.has_explicit_stats = True
        # Keep the feature maps the decoder reads where its EV74 input stage can reach them.
        backbone_options.advanced_execution.postprocess_target = "EV74"

        # The decoder's inputs are tensors, so Neat keeps the MPK's own quantization and layout adapters.
        decoder_options = pyneat.ModelOptions()

        decoder_options.preprocess.kind = pyneat.InputKind.Tensor
        decoder_options.preprocess.resize.enable = pyneat.AutoFlag.Off
        decoder_options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
        decoder_options.preprocess.normalize.enable = pyneat.AutoFlag.Off

        self.backbone = pyneat.Model(str(backbone), backbone_options)
        self.decoder = pyneat.Model(str(decoder), decoder_options)

        self._backbone_runner: Any | None = None
        self._decoder_runner: Any | None = None

    def __enter__(self) -> RtDetrV2R50vdM:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        decoder, backbone = self._decoder_runner, self._backbone_runner
        self._decoder_runner = self._backbone_runner = None

        try:
            if decoder is not None:
                decoder.close()
        finally:
            if backbone is not None:
                backbone.close()

    def infer(self, frame_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> np.ndarray:
        """Detect objects in an HWC uint8 RGB frame, returning owned float32 [N, 6] rows.

        Each row holds [x1, y1, x2, y2, score, category_id] in frame pixels, best score first.
        """
        if frame_rgb.dtype != np.uint8 or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or not frame_rgb.size:
            raise ValueError(f"expected an HWC uint8 RGB frame, got {frame_rgb.dtype} {frame_rgb.shape}")

        height, width = frame_rgb.shape[:2]
        if width > self.max_frame_width or height > self.max_frame_height:
            raise ValueError(
                f"the {width}x{height} frame exceeds the {self.max_frame_width}x{self.max_frame_height} frame limit"
            )

        tensor = self.frame_tensor(frame_rgb)

        # A failed run may leave a runner mid-frame, so the next call builds new ones.
        try:
            if self._backbone_runner is None:
                self._backbone_runner = self.backbone.build([tensor], run_options=self._run_options())

            backbone_outputs = self._backbone_runner.run([tensor], timeout_ms=timeout_ms)

            decoder_inputs = self.decoder_inputs(backbone_outputs)
            if self._decoder_runner is None:
                self._decoder_runner = self.decoder.build(decoder_inputs, run_options=self._run_options())

            decoder_outputs = self._decoder_runner.run(decoder_inputs, timeout_ms=timeout_ms)

            return self.detections(decoder_outputs, width, height)
        except BaseException:
            self.close()
            raise

    @classmethod
    def decoder_inputs(cls, outputs: list[Any]) -> list[Any]:
        """Forward the backbone feature maps and copy the selected queries to decoder input tensors."""
        if len(outputs) != 5:
            raise RuntimeError(
                f"expected three backbone feature maps, proposal scores and box offsets, got {len(outputs)} tensors"
            )

        *maps, scores, offsets = outputs
        selected, references = cls.select_queries(
            [feature_map.to_numpy(copy=False) for feature_map in maps],
            scores.to_numpy(copy=False),
            offsets.to_numpy(copy=False),
        )

        queries = [
            pyneat.Tensor.from_numpy(
                rows, copy=True, layout=pyneat.TensorLayout.Unknown, memory=pyneat.TensorMemory.EV74
            )
            for rows in (selected, references)
        ]

        return [*maps, *queries]

    @staticmethod
    def frame_tensor(frame_rgb: np.ndarray) -> Any:
        frame_rgb = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        # PyNeat rejects a read-only frame and a zero stride, and np.ascontiguousarray keeps both.
        if not frame_rgb.flags.writeable or 0 in frame_rgb.strides:
            frame_rgb = frame_rgb.copy(order="C")

        return pyneat.Tensor.from_numpy(
            frame_rgb,
            copy=True,
            image_format=pyneat.PixelFormat.RGB,
            memory=pyneat.TensorMemory.EV74,
        )

    @classmethod
    def select_queries(
        cls, maps: list[np.ndarray], scores: np.ndarray, offsets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Gather the feature rows and reference logits of the best QUERY_COUNT proposals, ties by lower index."""
        anchors, inside = cls.anchors()
        expected = {
            **{f"map {side}": (1, side, side, cls.QUERY_WIDTH) for side in cls.MAP_SIDES},
            "scores": (1, len(anchors)),
            "offsets": (1, len(anchors), 4),
        }
        for (name, shape), array in zip(expected.items(), (*maps, scores, offsets), strict=True):
            if array.shape != shape or array.dtype != np.float32:
                raise ValueError(f"expected float32 {name} of shape {shape}, got {array.dtype} {array.shape}")

        if not np.isfinite(scores).all() or not np.isfinite(offsets).all():
            raise ValueError("non-finite backbone proposals")

        order = cls.best(scores[0], cls.QUERY_COUNT)

        selected = np.empty((cls.QUERY_COUNT, cls.QUERY_WIDTH), np.float32)
        start = 0
        for feature_map in maps:
            rows = feature_map.reshape(-1, cls.QUERY_WIDTH)
            in_map = (order >= start) & (order < start + len(rows))
            selected[in_map] = rows[order[in_map] - start]
            start += len(rows)
        # The reference implementation zeroes the features of the cells whose anchor touches the image border.
        selected[~inside[order]] = 0

        references = np.clip(offsets[0, order] + anchors[order], -cls.REFERENCE_BOUND, cls.REFERENCE_BOUND)

        # PyNeat cannot copy an array whose first axis comes from [None], because its stride is zero.
        return selected.reshape(1, *selected.shape), references.reshape(1, *references.shape)

    @staticmethod
    def best(scores: np.ndarray, count: int) -> np.ndarray:
        """The indices of the count highest scores, best first and ties by lower index.

        Sorting only the scores that can rank takes an eighth of the time of sorting all 24,000 query-class pairs.
        """
        lowest = np.partition(scores, -count)[-count]
        candidates = np.flatnonzero(scores >= lowest)

        return candidates[np.argsort(-scores[candidates], kind="stable")[:count]]

    @classmethod
    @lru_cache(maxsize=1)
    def anchors(cls) -> tuple[np.ndarray, np.ndarray]:
        """Each map cell's anchor box as cxcywh logits, and whether the anchor lies inside the image margin.

        An anchor outside the margin is infinite, so its offset changes nothing and its reference is the bound.
        """
        boxes = []
        for level, side in enumerate(cls.MAP_SIDES):
            y, x = np.meshgrid(*[(np.arange(side, dtype=np.float32) + 0.5) / side] * 2, indexing="ij")
            size = np.full_like(x, cls.ANCHOR_SIZE * 2.0**level)
            boxes.append(np.stack([x, y, size, size], axis=-1).reshape(-1, 4))
        anchors = np.concatenate(boxes)

        inside = ((anchors > cls.ANCHOR_MARGIN) & (anchors < 1 - cls.ANCHOR_MARGIN)).all(axis=1)
        logits = np.where(inside[:, None], np.log(anchors / (1 - anchors)), np.inf).astype(np.float32)

        return logits, inside

    @classmethod
    def detections(cls, outputs: list[Any], width: int, height: int) -> np.ndarray:
        """Decode the decoder's output tensors to float32 [N, 6] rows in frame pixels, best score first."""
        if len(outputs) != 3:
            raise RuntimeError(f"expected the decoder's box references, box offsets and logits, got {len(outputs)}")

        return cls.decode_boxes(*(output.to_numpy(copy=False) for output in outputs), width, height)

    @classmethod
    def decode_boxes(
        cls, references: np.ndarray, offsets: np.ndarray, logits: np.ndarray, width: int, height: int
    ) -> np.ndarray:
        """Keep the best MAX_DETECTIONS query-class pairs, scale their boxes to the frame and map COCO IDs."""
        for name, array, columns in (
            ("references", references, 4),
            ("offsets", offsets, 4),
            ("logits", logits, cls.CLASSES),
        ):
            if array.shape != (1, cls.QUERY_COUNT, columns) or array.dtype != np.float32:
                raise RuntimeError(f"unexpected decoder {name}: {array.dtype} {array.shape}")

            if not np.isfinite(array).all():
                raise ValueError(f"non-finite decoder {name}")

        scores = logits.reshape(-1)
        order = cls.best(scores, cls.MAX_DETECTIONS)
        queries, labels = np.divmod(order, cls.CLASSES)

        # The last two box updates run here in float32. BF16 would round a coordinate by up to 1/512 of the frame.
        center_x, center_y, box_width, box_height = cls.sigmoid(references[0, queries] + offsets[0, queries]).T
        boxes = np.stack(
            [
                np.clip((center_x - box_width / 2) * width, 0, width),
                np.clip((center_y - box_height / 2) * height, 0, height),
                np.clip((center_x + box_width / 2) * width, 0, width),
                np.clip((center_y + box_height / 2) * height, 0, height),
                cls.sigmoid(scores[order]),
                np.asarray(cls.CATEGORY_IDS, np.float32)[labels],
            ],
            axis=1,
        ).astype(np.float32)

        return boxes[(boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])]

    @staticmethod
    def sigmoid(logits: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-logits))

    @staticmethod
    def _run_options() -> Any:
        # The decoder reads the backbone's feature maps in their output buffers, without a copy.
        options = pyneat.RunOptions()
        options.output_memory = pyneat.OutputMemory.ZeroCopy
        return options

    @staticmethod
    def _find_mpks(model_package_dir: Path) -> tuple[Path, Path]:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks: list[Path] = []
        for role in ("backbone", "decoder"):
            matches = [path for path in sorted(model_package_dir.glob(f"*_{role}_mpk.tar.gz")) if path.is_file()]
            if len(matches) != 1:
                raise ValueError(f"expected one *_{role}_mpk.tar.gz in {model_package_dir}, found {len(matches)}")
            mpks.append(matches[0])

        return mpks[0], mpks[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="image to detect objects in")
    args = parser.parse_args(argv)

    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise SystemExit(f"could not read image: {args.input}")

    frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Size the backbone's input buffer to this image.
    height, width = frame.shape[:2]

    try:
        detector = RtDetrV2R50vdM(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with detector:
        boxes = detector.infer(frame)

    for x1, y1, x2, y2, score, category_id in boxes:
        print(f"class={int(category_id)} score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
