"""Run RT-DETRv2 R50vd object detection on a Modalix DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

# Copied from models/dfine_n/scripts/inference.py

from __future__ import annotations

import argparse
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


class RtDetrV2R50vd:
    """Runs RT-DETRv2 R50vd backbone, CPU query selection, and transformer decoder on RGB frames."""

    # The backbone scores one proposal per cell of its 80x80, 40x40 and 20x20 maps, and the decoder takes the best
    # QUERY_COUNT of them.
    PROPOSALS = 8_400
    QUERY_COUNT = 300
    QUERY_WIDTH = 256
    CLASSES = 80
    # Neat's DetrFocal BoxDecode returns integer corners, so a 65,536x65,536 virtual canvas preserves
    # exact BF16 coordinates in [0, 1] and rescales to any frame size without rebuilding the decoder runner.
    BOX_DECODE_CANVAS = 65_536
    # Class index i is the i-th COCO category ID in ascending order. COCO leaves the listed IDs unused.
    CATEGORY_IDS = tuple(
        category for category in range(1, 91) if category not in (12, 26, 29, 30, 45, 66, 68, 69, 71, 83)
    )

    def __init__(
        self, model_package_dir: str | Path, *, max_frame_width: int = 1280, max_frame_height: int = 720
    ) -> None:
        if max_frame_width < 1:
            raise ValueError(f"max_frame_width must be a positive integer, got {max_frame_width!r}")

        if max_frame_height < 1:
            raise ValueError(f"max_frame_height must be a positive integer, got {max_frame_height!r}")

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
        # Keep the attention memory the decoder reads where its EV74 input stage can reach it.
        backbone_options.advanced_execution.postprocess_target = "EV74"

        # The decoder's inputs are tensors, so Neat keeps the MPK's own quantization and layout adapters.
        decoder_options = pyneat.ModelOptions()

        decoder_options.preprocess.kind = pyneat.InputKind.Tensor
        decoder_options.preprocess.resize.enable = pyneat.AutoFlag.Off
        decoder_options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
        decoder_options.preprocess.normalize.enable = pyneat.AutoFlag.Off

        decoder_options.decode_type = pyneat.BoxDecodeType.DetrFocal
        decoder_options.num_classes = self.CLASSES
        decoder_options.top_k = self.QUERY_COUNT
        decoder_options.score_threshold = 0.0
        decoder_options.boxdecode_original_width = self.BOX_DECODE_CANVAS
        decoder_options.boxdecode_original_height = self.BOX_DECODE_CANVAS
        decoder_options.boxdecode_resize_mode = pyneat.ResizeMode.Stretch

        self.backbone = pyneat.Model(str(backbone), backbone_options)
        self.decoder = pyneat.Model(str(decoder), decoder_options)

        self._backbone_runner: Any | None = None
        self._decoder_runner: Any | None = None

    def __enter__(self) -> RtDetrV2R50vd:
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
        """Forward the backbone attention memory and copy the selected queries to decoder input tensors."""
        if len(outputs) != 4:
            raise RuntimeError(
                "expected the backbone's attention memory, query content, proposal scores and reference logits, "
                f"got {len(outputs)} tensors"
            )

        memory, content, scores, references = outputs
        query_content, query_references = cls.select_top_queries(
            scores.to_numpy(copy=False), content.to_numpy(copy=False), references.to_numpy(copy=False)
        )

        decoder_queries = []
        for rows in (query_content, query_references):
            tensor = pyneat.Tensor.from_numpy(
                rows, copy=True, layout=pyneat.TensorLayout.Unknown, memory=pyneat.TensorMemory.EV74
            )
            # Carry the frame's preprocessing record from the backbone outputs to the decoder inputs.
            tensor.semantic.preprocess = content.semantic.preprocess
            decoder_queries.append(tensor)

        return [memory, *decoder_queries]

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
    def select_top_queries(
        cls, scores: np.ndarray, content: np.ndarray, references: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Gather the best QUERY_COUNT query content and reference rows, breaking ties by lower index."""
        expected = {
            "scores": (1, cls.PROPOSALS),
            "content": (1, cls.PROPOSALS, cls.QUERY_WIDTH),
            "references": (1, cls.PROPOSALS, 4),
        }
        arrays = {"scores": scores, "content": content, "references": references}
        for name, array in arrays.items():
            if array.shape != expected[name] or array.dtype != np.float32:
                raise ValueError(f"expected float32 {name} of shape {expected[name]}, got {array.dtype} {array.shape}")

            if not np.isfinite(array).all():
                raise ValueError(f"non-finite backbone {name}")

        order = np.argsort(-scores, axis=1, kind="stable")[0, : cls.QUERY_COUNT]
        query_content = content[0, order, :].reshape(1, cls.QUERY_COUNT, cls.QUERY_WIDTH)
        query_references = references[0, order, :].reshape(1, cls.QUERY_COUNT, 4)

        return query_content, query_references

    @classmethod
    def detections(cls, outputs: list[Any], width: int, height: int) -> np.ndarray:
        """Read Neat's DetrFocal BoxDecode result, rescale to image pixels, drop empty boxes and map COCO IDs."""
        decoded = pyneat.decode_bbox(outputs, strict=True)
        if len(decoded) != 1:
            raise RuntimeError(f"expected one detection tensor from DetrFocal BoxDecode, got {len(decoded)}")

        boxes = decoded[0].to_numpy(copy=True)
        if boxes.ndim != 2 or boxes.shape[1] != 6:
            raise RuntimeError(f"expected detections with shape [N, 6], got {boxes.shape}")

        if not np.isfinite(boxes).all():
            raise ValueError("MPK output contains non-finite values")

        boxes = boxes.astype(np.float32, copy=False)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] * (width / cls.BOX_DECODE_CANVAS), 0, width)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] * (height / cls.BOX_DECODE_CANVAS), 0, height)

        labels = boxes[:, 5]
        if ((labels < 0) | (labels >= cls.CLASSES)).any():
            raise ValueError("RT-DETRv2 R50vd returned an invalid class index")

        non_empty = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes = boxes[non_empty]
        boxes[:, 5] = np.asarray(cls.CATEGORY_IDS, np.float32)[boxes[:, 5].astype(np.int64)]

        return boxes

    @staticmethod
    def _run_options() -> Any:
        # The decoder reads the backbone's attention memory in its output buffer, without a copy.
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
        detector = RtDetrV2R50vd(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with detector:
        boxes = detector.infer(frame)

    for x1, y1, x2, y2, score, category_id in boxes:
        print(f"class={int(category_id)} score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
