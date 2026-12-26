"""Segment named objects, or objects like an example region, in an image with YOLOE-26-seg on a Modalix DevKit.

See docs/getting-started.md for environment setup, tokenizers installation, and package extraction.
"""

# Copied from models/yoloe_26s/scripts/inference.py, with the masks of models/yolo26s_seg/scripts/inference.py.

from __future__ import annotations

import argparse
import json
import math
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tokenizers import Tokenizer

# The host baseline uses the detector defaults without loading a DevKit model.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


class Yoloe26lSeg:
    """Segments named objects with a MobileCLIP2-B text encoder, objects like an example region with a visual prompt
    encoder, and both with a YOLOE-26-seg detector.

    Call encode_prompts() once, then pass the prompt embeddings to infer() for each image.
    """

    IMAGE_SIZE = 640
    # The decoder's masks cover the letterboxed 640x640 input at a quarter of its resolution.
    MASK_SIZE = 160
    # The visual prompt encoder takes an example region as a mask on the grid of the detector's finest level.
    MASK_STRIDE = 8
    MASK_GRID = IMAGE_SIZE // MASK_STRIDE
    PROMPT_SLOTS = 80
    EMBEDDING_SIZE = 512
    CONTEXT_TOKENS = 77
    END_OF_TEXT = 49407
    # Ultralytics pads CLIP tokens after the end-of-text token with token 0, "!".
    PAD_TOKEN = 0
    INFERENCE_TIMEOUT_MS = 120_000
    # Ultralytics' COCO val thresholds: low-confidence detections for the precision-recall curves, class-wise NMS.
    TOP_K = 300
    SCORE_THRESHOLD = 0.001
    IOU_THRESHOLD = 0.7

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        top_k: int = TOP_K,
        score_threshold: float = SCORE_THRESHOLD,
        iou_threshold: float = IOU_THRESHOLD,
    ) -> None:
        # BoxDecode output capacity, independent of the default detection limit.
        max_top_k = 65_536
        if not 1 <= top_k <= max_top_k:
            raise ValueError(f"top_k must be from 1 to {max_top_k}, got {top_k!r}")

        if not 0 <= score_threshold <= 1:
            raise ValueError(f"score_threshold must be between 0 and 1, got {score_threshold!r}")

        # YOLO26's BoxDecode skips NMS at 0, which Ultralytics never does for this model.
        if not 0 < iou_threshold <= 1:
            raise ValueError(f"iou_threshold must be above 0 and at most 1, got {iou_threshold!r}")

        self.top_k = top_k
        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold

        model_package_dir = Path(model_package_dir)
        archives = self._find_mpks(model_package_dir)
        prompt_assets = model_package_dir / "prompt_assets"
        self._tokenizer = self._load_tokenizer(prompt_assets / "tokenizer.json")
        self._token_table = self._load_token_table(prompt_assets / "token_embedding_table.npy")

        self._text_input_names = self._input_names(archives["text_encoder"])
        self._visual_input_names = self._input_names(archives["visual_prompt_encoder"])
        self._detector_input_names = self._input_names(archives["detector"])

        # Both encoders take tensors prepared on the CPU.
        encoder_options = pyneat.ModelOptions()
        encoder_options.preprocess.kind = pyneat.InputKind.Tensor

        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Tensor

        # Class-wise NMS on the one-to-many head, as Ultralytics validates YOLOE-26. Its predict suppresses across
        # classes at IoU 0.5 instead, which BoxDecode cannot: it has no class-agnostic NMS.
        options.decode_type = pyneat.BoxDecodeType.YoloV26Seg
        options.num_classes = self.PROMPT_SLOTS
        options.top_k = self.top_k
        options.score_threshold = self.score_threshold
        options.nms_iou_threshold = self.iou_threshold
        options.boxdecode_original_width = self.IMAGE_SIZE
        options.boxdecode_original_height = self.IMAGE_SIZE
        options.boxdecode_resize_mode = pyneat.ResizeMode.Letterbox

        self.text_encoder = pyneat.Model(str(archives["text_encoder"]), encoder_options)
        self.visual_prompt_encoder = pyneat.Model(str(archives["visual_prompt_encoder"]), encoder_options)
        self.detector = pyneat.Model(str(archives["detector"]), options)
        self._text_input_specs = self.text_encoder.input_specs()
        self._visual_input_specs = self.visual_prompt_encoder.input_specs()
        self._detector_input_specs = self.detector.input_specs()
        self._detector_runner: Any | None = None

    def __enter__(self) -> Yoloe26lSeg:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._detector_runner = self._detector_runner, None
        if runner is not None:
            runner.close()

    def infer(
        self, image: np.ndarray, prompt_embeddings: PromptEmbeddings, *, timeout_ms: int = INFERENCE_TIMEOUT_MS
    ) -> Segmentations:
        """Segment prepared prompts in an HWC uint8 RGB image, returning owned boxes and masks, best score first.

        Each box row holds [x1, y1, x2, y2, score, class_index] in whole source-image pixels, indexing
        prompt_embeddings.names. Each mask covers its box.
        """
        prepared, geometry = self.prepare_image(image)
        # Without a prompt nothing can be detected, so the detector does not run.
        if not prompt_embeddings.names:
            return Segmentations(np.empty((0, 6), np.float32), ())

        tensors = self.detector_inputs(prepared, prompt_embeddings)
        if self._detector_runner is None:
            self._detector_runner = self.detector.build(tensors)

        try:
            outputs = self._detector_runner.run(tensors, timeout_ms=timeout_ms)
        except BaseException:
            # A runner that failed or timed out may still hold the request, so the next call builds a fresh one.
            self.close()
            raise

        boxes, input_masks = self.detections(outputs, geometry, prompt_embeddings)

        return Segmentations(boxes, self.restore_masks(boxes, input_masks, geometry))

    def encode_prompts(self, prompts: Sequence[str | VisualPrompt]) -> PromptEmbeddings:
        """Encode up to 80 distinct prompts into owned float32 class embeddings and an active-slot mask.

        A name runs the text encoder, a VisualPrompt the visual prompt encoder; each prompt fills the next slot.
        """
        if isinstance(prompts, str):
            raise ValueError("pass a list of prompts, not one string")

        prompts = tuple(prompts)
        names = self._validate_names(
            [prompt.name if isinstance(prompt, VisualPrompt) else prompt for prompt in prompts]
        )
        # Every prompt is checked before any encoder runs: a name's tokens, an example's image and box.
        checked = [
            self._checked_example(prompt) if isinstance(prompt, VisualPrompt) else self._token_ids(prompt)
            for prompt in prompts
        ]

        vectors = np.zeros((self.PROMPT_SLOTS, self.EMBEDDING_SIZE), np.float32)
        mask = np.zeros(self.PROMPT_SLOTS, np.float32)

        runners: dict[str, Any] = {}
        try:
            for slot, (name, prompt) in enumerate(zip(names, checked, strict=True)):
                if isinstance(prompt, VisualPrompt):
                    encoder, tensors = "visual_prompt_encoder", self.visual_inputs(prompt.image, prompt.box)
                else:
                    encoder, tensors = "text_encoder", self._text_tensors(prompt)
                if encoder not in runners:
                    runners[encoder] = getattr(self, encoder).build(tensors)

                outputs = runners[encoder].run(tensors, timeout_ms=self.INFERENCE_TIMEOUT_MS)
                vectors[slot] = self._unit_vector(outputs, name)
                mask[slot] = 1
        finally:
            for runner in runners.values():
                runner.close()

        return PromptEmbeddings(names, vectors, mask)

    def text_inputs(self, name: str) -> list[Any]:
        """Tokenize one name, look up its token vectors and mark its end-of-text token, in MPK input order."""
        return self._text_tensors(self._token_ids(name))

    def visual_inputs(self, image: np.ndarray, box_xyxy: Sequence[float]) -> list[Any]:
        """Letterbox an HWC uint8 RGB image and mark the example box [x1, y1, x2, y2] in its pixels, in MPK input
        order."""
        prepared, (_, _, _, width, height) = self.prepare_image(image)
        mask = self.region_mask(np.asarray(box_xyxy, np.float64), (width, height))
        # The MPK takes the mask channels-last, [1, 80, 80, 1]: with one channel, the same values in the same order.
        values = {"images": prepared[None], "region_mask": mask.reshape(1, self.MASK_GRID, self.MASK_GRID, 1)}

        return self._owned_tensors(self._visual_input_names, self._visual_input_specs, values)

    @classmethod
    def region_mask(cls, box_xyxy: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
        """Mark an example box for the visual prompt encoder: float32 [1, 1, 80, 80], one on each cell of the stride-8
        grid of the 640x640 letterbox that the box covers, zero elsewhere.

        box_xyxy is [x1, y1, x2, y2] in the pixels of an image of image_size (width, height), and is clipped to the
        image. As Ultralytics marks a visual prompt's box, a cell is covered when its top-left corner lies inside the
        box. A box too narrow or too short to hold a corner covers the one column or row it lies in, so every box
        marks a cell.
        """
        width, height = image_size
        box = np.asarray(box_xyxy, np.float64)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError(f"expected a finite box [x1, y1, x2, y2], got {box_xyxy!r}")

        x1, x2 = box[[0, 2]].clip(0, width)
        y1, y2 = box[[1, 3]].clip(0, height)
        if not (x2 > x1 and y2 > y1):
            raise ValueError(f"the box {box.tolist()} covers no part of the {width}x{height} image")

        gain, _, (left, top, _, _) = cls._letterbox(width, height)
        columns = cls._cells((x1 * gain + left) / cls.MASK_STRIDE, (x2 * gain + left) / cls.MASK_STRIDE)
        rows = cls._cells((y1 * gain + top) / cls.MASK_STRIDE, (y2 * gain + top) / cls.MASK_STRIDE)
        mask = np.zeros((1, 1, cls.MASK_GRID, cls.MASK_GRID), np.float32)
        mask[0, 0, rows, columns] = 1

        return mask

    @classmethod
    def prepare_image(cls, image: np.ndarray) -> tuple[np.ndarray, tuple[float, int, int, int, int]]:
        """Letterbox an HWC uint8 RGB image to float32 [640, 640, 3] in [0, 1] and return (gain, left, top, w, h)."""
        width, height = cls._image_size(image)
        gain, resized, (left, top, right, bottom) = cls._letterbox(width, height)

        if resized != (width, height):
            image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)
        image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

        return image.astype(np.float32) / np.float32(255), (gain, left, top, width, height)

    def detector_inputs(self, image: np.ndarray, prompt_embeddings: PromptEmbeddings) -> list[Any]:
        """Pair one prepared image with the prepared names, in MPK input order."""
        values = {
            "images": image[None],
            "text_embeddings": prompt_embeddings.vectors[None],
            "prompt_mask": prompt_embeddings.mask[None],
        }

        return self._owned_tensors(self._detector_input_names, self._detector_input_specs, values)

    @classmethod
    def detections(
        cls, outputs: list[Any], geometry: tuple[float, int, int, int, int], prompt_embeddings: PromptEmbeddings
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read Neat's BoxDecode result and keep the used slots: owned float32 [N, 6] source-image boxes, and their
        uint8 [N, 160, 160] probability masks on the letterbox."""
        # BoxDecode sees the letterbox as the image, so it returns whole letterbox pixels, and masks over it.
        decoded = pyneat.decode_segmentation(outputs, clamp_to=(cls.IMAGE_SIZE, cls.IMAGE_SIZE), strict=True)
        if len(decoded) != 1:
            raise RuntimeError(f"expected one segmentation result, got {len(decoded)}")

        boxes = decoded[0].boxes.to_numpy(copy=True)
        input_masks = decoded[0].masks.to_numpy(copy=True)
        if boxes.ndim != 2 or boxes.shape[1] != 6 or input_masks.shape != (len(boxes), cls.MASK_SIZE, cls.MASK_SIZE):
            raise RuntimeError(
                f"expected [N, 6] boxes with [N, 160, 160] masks, got {boxes.shape}, {input_masks.shape}"
            )

        if not np.isfinite(boxes).all():
            raise RuntimeError("YOLOE-26-seg returned non-finite detections")

        labels = boxes[:, 5]
        if ((labels < 0) | (labels >= cls.PROMPT_SLOTS)).any():
            raise RuntimeError("YOLOE-26-seg returned an invalid class index")

        # The graph scores an unused slot 0, which only a score threshold of 0 keeps, and such a row names no prompt.
        used = prompt_embeddings.mask[labels.astype(np.int64)] > 0

        return cls.source_boxes(boxes[used], geometry), input_masks[used]

    @staticmethod
    def source_boxes(boxes: np.ndarray, geometry: tuple[float, int, int, int, int]) -> np.ndarray:
        """Map float32 [N, 6] letterbox rows onto the source image, to its nearest whole pixels, clipped to it.

        Whole pixels give each box the exact pixel extent of its mask.
        """
        gain, left, top, width, height = geometry
        corners = (boxes[:, :4].astype(np.float64) - [left, top] * 2) / gain
        # Halves round up. On the corners the clip keeps, zero or more, that equals BoxDecode's std::lround, which
        # rounds halves away from zero.
        corners = np.floor(corners + 0.5)
        corners[:, 0::2] = corners[:, 0::2].clip(0, width)
        corners[:, 1::2] = corners[:, 1::2].clip(0, height)
        restored = boxes.astype(np.float32, copy=True)
        restored[:, :4] = corners

        return restored

    @classmethod
    def restore_masks(
        cls, boxes: np.ndarray, input_masks: np.ndarray, geometry: tuple[float, int, int, int, int]
    ) -> tuple[np.ndarray, ...]:
        """Undo the letterbox: resample each 160x160 mask at the source pixels its box covers, then threshold it.

        Each source pixel reads the mask at its center's position in the letterbox, bilinearly and without corner
        alignment, as Ultralytics resizes masks. The box rows are source_boxes() rows.
        """
        _, left, top, width, height = geometry
        _, (resized_width, resized_height), _ = cls._letterbox(width, height)

        # Mask cells per source pixel, and the mask position of the center of the source's first pixel.
        cell = cls.IMAGE_SIZE / cls.MASK_SIZE
        step_x, step_y = resized_width / width / cell, resized_height / height / cell
        first_x, first_y = left / cell + step_x / 2 - 0.5, top / cell + step_y / 2 - 0.5

        masks = []
        for (x1, y1, x2, y2), input_mask in zip(boxes[:, :4].astype(int), input_masks, strict=True):
            # A box whose far corner lies before its near one covers no pixel, as Ultralytics crops it.
            mask = np.zeros((max(y2 - y1, 0), max(x2 - x1, 0)), bool)
            # A sliver at the image's edge can round to an empty box, which OpenCV cannot resample.
            if mask.size:
                source_to_mask = np.array([[step_x, 0, first_x + x1 * step_x], [0, step_y, first_y + y1 * step_y]])
                probabilities = cv2.warpAffine(
                    input_mask,
                    source_to_mask,
                    (mask.shape[1], mask.shape[0]),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                mask = probabilities > 127  # Half of 255.
            masks.append(mask)

        return tuple(masks)

    @staticmethod
    def _image_size(image: np.ndarray) -> tuple[int, int]:
        """The (width, height) of an HWC uint8 RGB image, which must be one."""
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError(f"expected a nonempty HWC uint8 RGB image, got {image.dtype} {image.shape}")

        return image.shape[1], image.shape[0]

    @classmethod
    def _checked_example(cls, prompt: VisualPrompt) -> VisualPrompt:
        """The example, once its image is an RGB image and its box covers part of it."""
        cls.region_mask(np.asarray(prompt.box, np.float64), cls._image_size(prompt.image))

        return prompt

    @classmethod
    def _letterbox(cls, width: int, height: int) -> tuple[float, tuple[int, int], tuple[int, int, int, int]]:
        """The scale, resized (width, height) and (left, top, right, bottom) padding of an image's letterbox, the
        padding split as Ultralytics' LetterBox splits it."""
        gain = min(cls.IMAGE_SIZE / height, cls.IMAGE_SIZE / width)
        resized = round(width * gain), round(height * gain)
        dx = (cls.IMAGE_SIZE - resized[0]) / 2
        dy = (cls.IMAGE_SIZE - resized[1]) / 2

        return gain, resized, (round(dx - 0.1), round(dy - 0.1), round(dx + 0.1), round(dy + 0.1))

    @classmethod
    def _cells(cls, start: float, end: float) -> slice:
        """The grid cells from start to end, in cells: those whose first edge lies in [start, end), else the one
        holding start, always inside the grid."""
        first, stop = math.ceil(start), math.ceil(end)
        if stop <= first:
            first = math.floor(start)
        first = min(max(first, 0), cls.MASK_GRID - 1)

        return slice(first, min(max(stop, first + 1), cls.MASK_GRID))

    @staticmethod
    def _find_mpks(model_package_dir: Path) -> dict[str, Path]:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        archives: dict[str, Path] = {}
        for role in ("text_encoder", "visual_prompt_encoder", "detector"):
            matches = [path for path in sorted(model_package_dir.glob(f"*_{role}_mpk.tar.gz")) if path.is_file()]
            if len(matches) != 1:
                raise ValueError(f"expected one *_{role}_mpk.tar.gz in {model_package_dir}, found {len(matches)}")
            archives[role] = matches[0]

        return archives

    @classmethod
    def _load_tokenizer(cls, path: Path) -> Any:
        if not path.is_file():
            raise FileNotFoundError(f"missing CLIP tokenizer: {path}")

        tokenizer = Tokenizer.from_file(str(path))
        tokenizer.no_truncation()
        tokenizer.enable_padding(length=cls.CONTEXT_TOKENS, pad_id=cls.PAD_TOKEN, pad_token="!")

        return tokenizer

    @classmethod
    def _load_token_table(cls, path: Path) -> np.ndarray:
        if not path.is_file():
            raise FileNotFoundError(f"missing CLIP token table: {path}")

        table = np.load(path, mmap_mode="r", allow_pickle=False)
        if table.shape != (cls.END_OF_TEXT + 1, cls.EMBEDDING_SIZE) or table.dtype != np.float32:
            raise ValueError(f"unexpected CLIP token table: {table.dtype} {table.shape}")

        return table

    @staticmethod
    def _input_names(archive: Path) -> list[str]:
        with tarfile.open(archive, "r:gz") as source:
            (manifest,) = [name for name in source.getnames() if name.endswith("_mpk.json")]
            return [node["name"] for node in json.load(source.extractfile(manifest))["input_nodes"]]

    def _token_ids(self, name: str) -> np.ndarray:
        ids = np.asarray(self._tokenizer.encode(name).ids, np.int64)
        if len(ids) != self.CONTEXT_TOKENS:
            raise ValueError(
                f"prompt {name!r} has {len(ids)} tokens, more than the {self.CONTEXT_TOKENS}-token context"
            )

        if ids[ids.argmax()] != self.END_OF_TEXT:
            raise ValueError(f"prompt {name!r} has no CLIP end-of-text token")

        return ids

    def _text_tensors(self, ids: np.ndarray) -> list[Any]:
        selector = np.zeros((1, 1, self.CONTEXT_TOKENS, 1), np.float32)
        # The end-of-text ID is the largest in CLIP's vocabulary, so argmax finds it.
        selector[0, 0, ids.argmax(), 0] = 1

        values = {"token_embeddings": self._token_table[ids][None, None], "eos_selector": selector}

        return self._owned_tensors(self._text_input_names, self._text_input_specs, values)

    @classmethod
    def _unit_vector(cls, outputs: list[Any], name: str) -> np.ndarray:
        if len(outputs) != 1:
            raise RuntimeError(f"expected one class embedding for {name!r}, got {len(outputs)} outputs")

        vector = np.asarray(outputs[0].to_numpy(copy=True), np.float32).reshape(cls.EMBEDDING_SIZE)
        norm = np.linalg.norm(vector)
        if not np.isfinite(vector).all() or abs(norm - 1) > 0.02:
            raise RuntimeError(f"invalid class embedding for {name!r}")

        return vector / norm

    @staticmethod
    def _owned_tensors(names: list[str], specs: list[Any], values: dict[str, np.ndarray]) -> list[Any]:
        if set(values) != set(names):
            raise ValueError(f"expected inputs {names}, got {list(values)}")

        tensors = []
        for name, spec in zip(names, specs, strict=True):
            value = np.asarray(values[name], np.float32)
            shape = tuple(spec.shape)
            if value.shape != shape:
                if value.shape[0] != 1 or value.shape[1:] != shape:
                    raise ValueError(f"{name}: expected {shape}, got {value.shape}")
                value = value[0]

            # A fresh C-ordered array, not a view, avoids the DMA-BUF transfer failure seen with prompt inputs.
            owned = np.array(value, order="C", copy=True)
            layout = pyneat.TensorLayout.HWC if owned.ndim in (3, 4) else pyneat.TensorLayout.Unknown
            tensors.append(pyneat.Tensor.from_numpy(owned, copy=True, layout=layout))

        return tensors

    @classmethod
    def _validate_names(cls, names: Sequence[str]) -> tuple[str, ...]:
        if isinstance(names, str):
            raise ValueError("pass a list of names, not one string")

        names = tuple(names)
        if len(names) > cls.PROMPT_SLOTS:
            raise ValueError(f"provide at most {cls.PROMPT_SLOTS} names, got {len(names)}")

        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("every name must be a nonempty string")

        if len(set(names)) != len(names):
            raise ValueError("names must be distinct")

        return names


@dataclass(frozen=True, eq=False)
class VisualPrompt:
    """An example region: its name, the HWC uint8 RGB image it lies in, and its box [x1, y1, x2, y2] in that image's
    pixels."""

    name: str
    image: np.ndarray
    box: Sequence[float]


@dataclass(frozen=True, eq=False)
class Segmentations:
    """Owned float32 [N, 6] boxes [x1, y1, x2, y2, score, class_index] in whole source pixels, and per-box bool masks,
    mask i covering rows y1 to y2 and columns x1 to x2 of box i."""

    boxes: np.ndarray
    masks: tuple[np.ndarray, ...]


@dataclass(frozen=True, eq=False)
class PromptEmbeddings:
    """Prepared prompt names, float32 [80, 512] unit class embeddings, and float32 [80] active-slot mask."""

    names: tuple[str, ...]
    vectors: np.ndarray
    mask: np.ndarray


def main(argv: list[str] | None = None) -> int:
    def json_list(text: str) -> list[Any]:
        try:
            values = json.loads(text)
        except json.JSONDecodeError as error:
            raise argparse.ArgumentTypeError(f"not valid JSON ({error})") from None

        if not isinstance(values, list):
            raise argparse.ArgumentTypeError("expected a JSON array")

        return values

    def prompt_names(text: str) -> list[str]:
        names = json_list(text)
        if not all(isinstance(name, str) for name in names):
            raise argparse.ArgumentTypeError(
                'expected a JSON array of strings, such as \'["person", "traffic light"]\''
            )

        return names

    def examples(text: str) -> list[tuple[str, list[float]]]:
        regions = json_list(text)
        if not all(
            isinstance(region, dict)
            and set(region) == {"name", "box"}
            and isinstance(region["name"], str)
            and isinstance(region["box"], list)
            and len(region["box"]) == 4
            and all(isinstance(value, int | float) for value in region["box"])
            for region in regions
        ):
            raise argparse.ArgumentTypeError(
                'expected a JSON array of {"name", "box"} objects, such as '
                '\'[{"name": "mug", "box": [10, 20, 90, 120]}]\''
            )

        return [(region["name"], region["box"]) for region in regions]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument(
        "--prompts", type=prompt_names, default=[], help='JSON array of names, e.g. \'["person", "dog"]\''
    )
    parser.add_argument(
        "--examples",
        type=examples,
        default=[],
        help="JSON array of named example regions of the input image, after the names, with boxes [x1, y1, x2, y2] in "
        'its pixels, e.g. \'[{"name": "my mug", "box": [10, 20, 90, 120]}]\'; up to 80 prompts in all',
    )
    parser.add_argument("--input", type=Path, required=True, help="image to segment the prompted objects in")
    args = parser.parse_args(argv)

    if args.input.is_dir():
        parser.error(f"expected one image file, got directory: {args.input}")

    try:
        Yoloe26lSeg._validate_names([*args.prompts, *(name for name, _ in args.examples)])
        if not args.prompts and not args.examples:
            raise ValueError("give --prompts, --examples or both")
        detector = Yoloe26lSeg(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with detector:
        bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise SystemExit(f"could not read image: {args.input}")

        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # A prompt longer than the text encoder's context, or a box outside the image, fails before any encoder runs.
        try:
            prompts = [*args.prompts, *(VisualPrompt(name, image, box) for name, box in args.examples)]
            prompt_embeddings = detector.encode_prompts(prompts)
        except ValueError as error:
            parser.error(str(error))

        segmentations = detector.infer(image, prompt_embeddings)

    for (x1, y1, x2, y2, score, index), mask in zip(segmentations.boxes, segmentations.masks, strict=True):
        name = prompt_embeddings.names[int(index)]
        print(
            f"class={int(index)} name={name} score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}] "
            f"mask_pixels={mask.sum()}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
