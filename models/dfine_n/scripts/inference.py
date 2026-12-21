"""Run D-FINE Nano object detection on a DevKit.

Activate the PyNeat environment and unzip the model package into dfine_n/. Then run

    python inference.py --model-package-dir dfine_n --input frame.jpg

Each detection lists the COCO category ID, confidence score and box corners in image pixels, best score first.
"""

# Copied from models/rf_detr_nano/scripts/inference.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# The FP32 baseline uses the query selection and box decoding on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


class DfineN:
    """Runs a backbone, CPU query selection and a transformer decoder to detect objects in RGB frames.

    Attributes:
        backbone: The backbone model. Neat stretches each frame to 640x640 and scales it to [0, 1].
        decoder: The decoder model. It reads the backbone's attention memory and the selected queries.
    """

    # The backbone scores this many proposals, and the decoder takes the best QUERY_COUNT of them.
    PROPOSALS = 2_000
    QUERY_COUNT = 300
    QUERY_WIDTH = 128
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
        """Configures both components from an extracted model package.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
            max_frame_width: Widest RGB frame the backbone accepts, in pixels.
            max_frame_height: Tallest RGB frame the backbone accepts, in pixels.
        """
        for name, value in (("max_frame_width", max_frame_width), ("max_frame_height", max_frame_height)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

        backbone, decoder = self._find_mpks(Path(model_package_dir))

        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height

        backbone_options = pyneat.ModelOptions()

        backbone_options.preprocess.kind = pyneat.InputKind.Image
        backbone_options.preprocess.input_max_width = max_frame_width
        backbone_options.preprocess.input_max_height = max_frame_height
        backbone_options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
        backbone_options.preprocess.resize.enable = pyneat.AutoFlag.On
        # D-FINE expects RGB scaled to [0, 1], with no ImageNet mean or std. The default mean 0 and stddev 1,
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

    def __enter__(self) -> DfineN:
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
        """Runs one synchronous detection pass through backbone, CPU query selection, and decoder.

        Args:
            frame_rgb: HWC uint8 RGB image no larger than max_frame_width by max_frame_height.
            timeout_ms: Per-component inference timeout in milliseconds.

        Returns:
            Owned float32 array of shape [N, 6] with rows [x1, y1, x2, y2, score, category_id] in frame pixels,
            best score first. N is at most QUERY_COUNT.

        Raises:
            ValueError: If the frame is not HWC uint8 RGB or exceeds the frame limits.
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
        """Pass the attention memory on unchanged and copy the selected queries to the decoder's EV74 memory.

        Args:
            outputs: The backbone's attention memory, query content, proposal scores and reference logits.

        Returns:
            The attention memory, the selected query content and the selected reference logits. The memory stays
            the backbone's output buffer, so keep these inputs until the decoder has consumed them.
        """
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
        """Copy an RGB frame to the memory the backbone reads."""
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
        """Match calibration.select_top_queries: gather the best QUERY_COUNT rows, breaking ties by lower index.

        Args:
            scores: Float32 proposal scores of shape (1, PROPOSALS).
            content: Float32 query content of shape (1, PROPOSALS, QUERY_WIDTH).
            references: Float32 reference logits of shape (1, PROPOSALS, 4).

        Returns:
            Owned query content of shape (1, QUERY_COUNT, QUERY_WIDTH) and reference logits of shape
            (1, QUERY_COUNT, 4), in descending score order.
        """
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
        """Read Neat's DetrFocal BoxDecode result, rescale to image pixels, drop empty boxes and map COCO IDs.

        Args:
            outputs: Decoder output tensors carrying DetrFocal BoxDecode results on the virtual canvas.
            width: Image width in pixels.
            height: Image height in pixels.

        Returns:
            Owned float32 array of shape [N, 6] with rows [x1, y1, x2, y2, score, category_id], best score first.
        """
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
        if ((labels < 0) | (labels >= cls.CLASSES) | (labels != np.floor(labels))).any():
            raise ValueError("D-FINE Nano returned an invalid class index")

        non_empty = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes = boxes[non_empty]
        boxes[:, 5] = np.asarray(cls.CATEGORY_IDS, np.float32)[boxes[:, 5].astype(np.int64)]

        return boxes

    @classmethod
    def decode_boxes(cls, outputs: list[Any], width: int, height: int) -> np.ndarray:
        """Decodes the decoder's outputs into float32 [N, 6] boxes in image pixels.

        D-FINE's decode: sigmoid class scores, the QUERY_COUNT best query-class pairs (a query may keep several
        classes), corners scaled to the image and clipped to it, empty boxes dropped, no NMS.

        Args:
            outputs: The decoder's pred_boxes, normalized [cx, cy, w, h] of shape (1, QUERY_COUNT, 4), and
                pred_logits of shape (1, QUERY_COUNT, CLASSES), both float32.
            width: Image width in pixels.
            height: Image height in pixels.

        Returns:
            Owned float32 array of shape [N, 6] with rows [x1, y1, x2, y2, score, category_id], best score first.

        Raises:
            RuntimeError: If the decoder did not return both outputs.
            ValueError: If an output's shape, data type or values are invalid.
        """
        if len(outputs) != 2:
            raise RuntimeError(f"expected the decoder's pred_boxes and pred_logits, got {len(outputs)} tensors")

        boxes, logits = (output.to_numpy(copy=False) for output in outputs)

        if boxes.dtype != np.float32 or logits.dtype != np.float32:
            raise ValueError(f"expected float32 decoder outputs, got {boxes.dtype} and {logits.dtype}")

        if boxes.shape != (1, cls.QUERY_COUNT, 4) or logits.shape != (1, cls.QUERY_COUNT, cls.CLASSES):
            raise ValueError(f"unexpected decoder outputs: pred_boxes={boxes.shape}, pred_logits={logits.shape}")

        if not (np.isfinite(boxes).all() and np.isfinite(logits).all()):
            raise ValueError("MPK output contains non-finite values")

        clipped_logits = np.clip(logits[0], -80, 80)
        scores = (1.0 / (1.0 + np.exp(-clipped_logits))).ravel()
        order = np.argsort(-scores, kind="stable")[: cls.QUERY_COUNT]

        cx, cy, w, h = boxes[0, order // cls.CLASSES].T
        x1 = np.clip((cx - w / 2) * width, 0, width)
        y1 = np.clip((cy - h / 2) * height, 0, height)
        x2 = np.clip((cx + w / 2) * width, 0, width)
        y2 = np.clip((cy + h / 2) * height, 0, height)

        non_empty = (x2 > x1) & (y2 > y1)
        categories = np.asarray(cls.CATEGORY_IDS, np.float32)[order % cls.CLASSES]
        detections = np.stack([x1, y1, x2, y2, scores[order], categories], axis=1)

        return detections[non_empty]

    @staticmethod
    def _run_options() -> Any:
        # The decoder reads the backbone's attention memory in its output buffer, without a copy.
        options = pyneat.RunOptions()
        options.output_memory = pyneat.OutputMemory.ZeroCopy
        return options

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
                or not path.match(f"dfine_n_?*_{role}_mpk.tar.gz")
            ):
                raise ValueError(f"not a D-FINE Nano backbone or decoder MPK: {path}")

            if role in mpks:
                raise ValueError(f"more than one {role} MPK: {mpks[role]} and {path}")

            mpks[role] = path
            builds.add(build)

        for role in ("backbone", "decoder"):
            if role not in mpks:
                raise FileNotFoundError(f"no {role} MPK named dfine_n_<build>_{role}_mpk.tar.gz in {model_package_dir}")

        if len(builds) > 1:
            raise ValueError(
                f"the backbone and decoder MPKs come from different builds: {mpks['backbone']}, {mpks['decoder']}"
            )

        return mpks["backbone"], mpks["decoder"]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="image to detect objects in")
    args = parser.parse_args(argv)

    try:
        DfineN._find_mpks(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    return args


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _print_detections(boxes: np.ndarray) -> None:
    for x1, y1, x2, y2, score, category_id in boxes:
        print(f"class={int(category_id)} score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    frame = _read_rgb(args.input)

    # Size the backbone's input buffer to this image.
    height, width = frame.shape[:2]
    with DfineN(args.model_package_dir, max_frame_width=width, max_frame_height=height) as detector:
        boxes = detector.infer(frame)
        _print_detections(boxes)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
