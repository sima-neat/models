"""Segment objects named by YOLOE-26-seg-pf's built-in vocabulary of 4585 names in an image on a Modalix DevKit.

See docs/getting-started.md for environment setup and package extraction.
"""

# The letterbox and mask restoration are copied from models/yoloe_26s_seg/scripts/inference.py; boxes round as
# Ultralytics crops masks.

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Host checks decode without loading a DevKit model.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


class Yoloe26nSegPf:
    """Segments objects of a built-in vocabulary without prompts: the MLA runs the network and its stride-32
    vocabulary, the CPU scores the vocabulary where strides 8 and 16 propose objects, then suppresses and masks."""

    IMAGE_SIZE = 640
    STRIDES = (8, 16, 32)
    # Strides 8 and 16 propose objects for the CPU's vocabulary; stride 32 scores the vocabulary on the MLA.
    PROPOSAL_LEVELS = (0, 1)
    # The decoder's masks cover the letterboxed 640x640 input at a quarter of its resolution.
    MASK_SIZE = 160
    MASK_COEFFICIENTS = 32
    INFERENCE_TIMEOUT_MS = 120_000
    # The graph's outputs, in MPK order (surgery.py).
    OUTPUTS = (
        "bbox_0",
        "bbox_1",
        "bbox_2",
        "proposal_logit_0",
        "proposal_logit_1",
        "class_feature_0",
        "class_feature_1",
        "class_logit_2",
        "mask_coeff_0",
        "mask_coeff_1",
        "mask_coeff_2",
        "mask_proto",
    )
    # Ultralytics 8.4.220's YOLOE predict defaults: score 0.25, NMS across names at IoU 0.5, 300 detections; and the
    # checkpoint's proposal probability at strides 8 and 16.
    TOP_K = 300
    SCORE_THRESHOLD = 0.25
    IOU_THRESHOLD = 0.5
    PROPOSAL_THRESHOLD = 0.001

    def __init__(
        self,
        model_package_dir: str | Path,
        *,
        top_k: int = TOP_K,
        score_threshold: float = SCORE_THRESHOLD,
        iou_threshold: float = IOU_THRESHOLD,
        proposal_threshold: float = PROPOSAL_THRESHOLD,
    ) -> None:
        if top_k < 1:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}")

        for name, value in (("score_threshold", score_threshold), ("proposal_threshold", proposal_threshold)):
            if not 0 < value < 1:
                raise ValueError(f"{name} must be above 0 and below 1, got {value!r}")

        if not 0 < iou_threshold <= 1:
            raise ValueError(f"iou_threshold must be above 0 and at most 1, got {iou_threshold!r}")

        self.top_k = top_k
        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold
        self.proposal_threshold = proposal_threshold

        model_package_dir = Path(model_package_dir)
        mpk = self._find_mpk(model_package_dir)
        self.vocabulary = self.load_vocabulary(model_package_dir / "model" / "vocabulary.npz")

        # The image is letterboxed on the CPU, as Ultralytics letterboxes it, and the heads are decoded on the CPU.
        # Neat 0.6.2's letterbox gave other heads: it rounds the resized short side up where Ultralytics rounds to
        # the nearest pixel, and with both at the same size its resize changed the INT8 heads (cosine 0.9925 on a 2x
        # downscale, 1.0 without a resize; DevKit, 2026-12-26), at the same throughput.
        options = pyneat.ModelOptions()
        options.preprocess.kind = pyneat.InputKind.Tensor

        self.model = pyneat.Model(str(mpk), options)
        self._runner: Any | None = None

    def __enter__(self) -> Yoloe26nSegPf:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, image: np.ndarray, *, timeout_ms: int = INFERENCE_TIMEOUT_MS) -> Segmentations:
        """Segment an HWC uint8 RGB image, returning owned boxes and masks, best score first.

        Each box row holds [x1, y1, x2, y2, score, name_index] in whole image pixels, indexing vocabulary.names. Each
        mask covers its box.
        """
        prepared, geometry = self.prepare_image(image)
        tensor = self._tensor(prepared)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except BaseException:
            # A runner that failed or timed out may still hold the request, so the next call builds a fresh one.
            self.close()
            raise

        return self.decode_prompt_free(
            self.heads(outputs, self.vocabulary),
            self.vocabulary,
            geometry,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
            iou_threshold=self.iou_threshold,
            proposal_threshold=self.proposal_threshold,
        )

    def frame_tensor(self, image: np.ndarray) -> Any:
        """The model's input for an HWC uint8 RGB image: its letterbox, as infer() sends it."""
        prepared, _ = self.prepare_image(image)
        return self._tensor(prepared)

    @classmethod
    def head_shapes(cls, vocabulary: Vocabulary) -> dict[str, tuple[int, int, int]]:
        """Each head's channels-last (H, W, C), by name: the grid of its stride, and its values per cell."""
        cells = {
            "bbox": 4,
            "proposal_logit": 1,
            "class_feature": vocabulary.weights[0].shape[0],
            "class_logit": len(vocabulary.names),
            "mask_coeff": cls.MASK_COEFFICIENTS,
        }
        shapes = {"mask_proto": (cls.MASK_SIZE, cls.MASK_SIZE, cls.MASK_COEFFICIENTS)}
        for name in cls.OUTPUTS:
            head, _, level = name.rpartition("_")
            if head in cells:
                grid = cls.IMAGE_SIZE // cls.STRIDES[int(level)]
                shapes[name] = (grid, grid, cells[head])

        return shapes

    @classmethod
    def heads(cls, outputs: list[Any], vocabulary: Vocabulary) -> dict[str, np.ndarray]:
        """Copy the model's outputs, in MPK order, into float32 channels-last heads by name.

        Each head must have its own shape, so outputs in another order fail, also two of the same size.
        """
        if len(outputs) != len(cls.OUTPUTS):
            raise RuntimeError(f"expected {len(cls.OUTPUTS)} YOLOE-26-seg-pf outputs, got {len(outputs)}")

        shapes = cls.head_shapes(vocabulary)
        heads = {}
        for name, output in zip(cls.OUTPUTS, outputs, strict=True):
            value = np.asarray(output.to_numpy(copy=True), np.float32)
            if value.shape != (1, *shapes[name]):
                raise RuntimeError(f"expected {name} as {[1, *shapes[name]]}, got {list(value.shape)}")

            if not np.isfinite(value).all():
                raise RuntimeError(f"YOLOE-26-seg-pf returned non-finite {name}")

            heads[name] = value[0]

        return heads

    @classmethod
    def decode_prompt_free(
        cls,
        heads: dict[str, np.ndarray],
        vocabulary: Vocabulary,
        geometry: tuple[float, int, int, int, int],
        *,
        top_k: int = TOP_K,
        score_threshold: float = SCORE_THRESHOLD,
        iou_threshold: float = IOU_THRESHOLD,
        proposal_threshold: float = PROPOSAL_THRESHOLD,
    ) -> Segmentations:
        """Decode channels-last heads into Ultralytics' prompt-free predictions, mapped onto the image geometry
        describes.

        1. At strides 8 and 16, keep the cells whose proposal probability passes proposal_threshold, and score each
           kept cell's class feature with that level's vocabulary layer. At stride 32, take the graph's logits.
        2. Give each cell its best name, and keep the cells whose sigmoid score passes score_threshold.
        3. Decode each box from the cell center and its four edge distances, in strides.
        4. Suppress any box that overlaps a better one above iou_threshold, whatever its name, keeping top_k.
        5. Multiply each mask coefficient row with the prototypes and take the sigmoid, over the whole letterbox.
        6. Undo the letterbox, rounding box corners up to whole image pixels; resample each mask at its box's image
           pixels, as Ultralytics' retina masks, and keep only detections whose mask holds a pixel.
        """
        names = len(vocabulary.names)
        features = vocabulary.weights[0].shape[0]
        logits = heads["class_logit_2"]
        widths = [heads[f"class_feature_{level}"].shape[-1] for level in cls.PROPOSAL_LEVELS]
        if logits.shape[-1] != names or any(width != features for width in widths):
            raise ValueError(
                f"the vocabulary of {names} names and {features} features does not match the graph's heads"
            )

        proposal_logit = math.log(proposal_threshold / (1 - proposal_threshold))
        corners, scores, labels, coefficients = [], [], [], []
        for level, stride in enumerate(cls.STRIDES):
            grid = heads[f"bbox_{level}"].shape[0]
            if level in cls.PROPOSAL_LEVELS:
                kept = np.flatnonzero(heads[f"proposal_logit_{level}"].reshape(-1) > proposal_logit)
                proposed = heads[f"class_feature_{level}"].reshape(-1, features)[kept]
                level_logits = proposed @ vocabulary.weights[level] + vocabulary.biases[level]
            else:
                kept = np.arange(grid * grid)
                level_logits = logits.reshape(-1, names)

            best = level_logits.argmax(axis=1)
            score = 1 / (1 + np.exp(-level_logits[np.arange(len(best)), best].astype(np.float64)))
            passed = score > score_threshold
            cells = kept[passed]

            rows, columns = np.divmod(cells, grid)
            centers = np.column_stack([columns, rows]) + 0.5
            distances = heads[f"bbox_{level}"].reshape(-1, 4)[cells]
            corners.append(np.hstack([centers - distances[:, :2], centers + distances[:, 2:]]) * stride)
            scores.append(score[passed])
            labels.append(best[passed])
            coefficients.append(heads[f"mask_coeff_{level}"].reshape(-1, cls.MASK_COEFFICIENTS)[cells])

        corners, scores, labels = np.concatenate(corners), np.concatenate(scores), np.concatenate(labels)
        selected = cls._suppress(corners, scores, iou_threshold, top_k)

        rows = np.column_stack([corners[selected], scores[selected], labels[selected]]).astype(np.float32)
        input_masks = cls._prototype_masks(heads["mask_proto"], np.concatenate(coefficients)[selected])
        boxes = cls.source_boxes(rows, geometry)
        masks = cls.restore_masks(boxes, input_masks, geometry)

        # As Ultralytics' predict, a detection whose mask holds no pixel is dropped.
        masked = [index for index, mask in enumerate(masks) if mask.any()]

        return Segmentations(boxes[masked], tuple(masks[index] for index in masked))

    @classmethod
    def prepare_image(cls, image: np.ndarray) -> tuple[np.ndarray, tuple[float, int, int, int, int]]:
        """Letterbox an HWC uint8 RGB image to float32 [640, 640, 3] in [0, 1] and return (gain, left, top, w, h)."""
        width, height = cls._image_size(image)
        gain, resized, (left, top, right, bottom) = cls._letterbox(width, height)

        if resized != (width, height):
            image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)
        image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

        return image.astype(np.float32) / np.float32(255), (gain, left, top, width, height)

    @staticmethod
    def source_boxes(boxes: np.ndarray, geometry: tuple[float, int, int, int, int]) -> np.ndarray:
        """Map float32 [N, 6] letterbox rows onto the source image, as whole pixels clipped to it.

        A box covers the pixel columns x with x1 <= x < x2, and the rows alike, as Ultralytics crops its masks, so
        each corner rounds up. Whole pixels give each box the exact pixel extent of its mask.
        """
        gain, left, top, width, height = geometry
        corners = np.ceil((boxes[:, :4].astype(np.float64) - [left, top] * 2) / gain)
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
            # A box whose distances sum below zero has a corner past the other one, and covers no pixel, as
            # Ultralytics crops it.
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

    @classmethod
    def load_vocabulary(cls, path: Path) -> Vocabulary:
        """Read the package's vocabulary: the names, and per proposal level a weight [features, names] and a bias."""
        if not path.is_file():
            raise FileNotFoundError(f"missing YOLOE-26-seg-pf vocabulary: {path}")

        with np.load(path, allow_pickle=False) as saved:
            names = tuple(str(name) for name in saved["names"])
            weights = tuple(np.ascontiguousarray(saved[f"weight_{level}"], np.float32) for level in cls.PROPOSAL_LEVELS)
            biases = tuple(np.ascontiguousarray(saved[f"bias_{level}"], np.float32) for level in cls.PROPOSAL_LEVELS)

        # Each level's layer maps the same class feature width onto every name.
        expected = ((weights[0].shape[0], len(names)), (len(names),))
        layers = [(weight.shape, bias.shape) for weight, bias in zip(weights, biases, strict=True)]
        if weights[0].ndim != 2 or any(layer != expected for layer in layers):
            raise ValueError(f"invalid YOLOE-26-seg-pf vocabulary {path}: {len(names)} names, layers {layers}")

        return Vocabulary(names, weights, biases)

    @staticmethod
    def _tensor(prepared: np.ndarray) -> Any:
        """The prepared image as the MPK's [1, 640, 640, 3] input."""
        # A fresh C-ordered array, not a view, so the batch axis has a real stride PyNeat can transfer.
        owned = np.array(prepared[None], order="C", copy=True)
        return pyneat.Tensor.from_numpy(owned, copy=True, layout=pyneat.TensorLayout.HWC)

    @staticmethod
    def _suppress(corners: np.ndarray, scores: np.ndarray, iou_threshold: float, top_k: int) -> np.ndarray:
        """The indices NMS keeps, best score first: each box suppresses the worse ones it overlaps above the
        threshold, whatever their names."""
        areas = np.prod(corners[:, 2:] - corners[:, :2], axis=1)
        order = np.argsort(-scores, kind="stable")
        selected = []
        while order.size and len(selected) < top_k:
            best, rest = order[0], order[1:]
            selected.append(best)
            top_left = np.maximum(corners[best, :2], corners[rest, :2])
            bottom_right = np.minimum(corners[best, 2:], corners[rest, 2:])
            overlap = np.prod((bottom_right - top_left).clip(0), axis=1)
            union = areas[best] + areas[rest] - overlap
            # Two boxes without area share no union, and their IoU is 0.
            iou = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
            order = rest[iou <= iou_threshold]

        return np.array(selected, int)

    @staticmethod
    def _prototype_masks(prototypes: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
        """255 times each mask's probability over the letterbox, truncated to uint8. restore_masks() cuts each to its
        box in image pixels."""
        logits = np.tensordot(coefficients, prototypes, axes=([1], [2]))
        return (255 / (1 + np.exp(-logits.clip(-80, 80)))).astype(np.uint8)

    @staticmethod
    def _image_size(image: np.ndarray) -> tuple[int, int]:
        """The (width, height) of an HWC uint8 RGB image, which must be one."""
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError(f"expected a nonempty HWC uint8 RGB image, got {image.dtype} {image.shape}")

        return image.shape[1], image.shape[0]

    @classmethod
    def _letterbox(cls, width: int, height: int) -> tuple[float, tuple[int, int], tuple[int, int, int, int]]:
        """The scale, resized (width, height) and (left, top, right, bottom) padding of an image's letterbox, the
        padding split as Ultralytics' LetterBox splits it."""
        gain = min(cls.IMAGE_SIZE / height, cls.IMAGE_SIZE / width)
        resized = round(width * gain), round(height * gain)
        dx = (cls.IMAGE_SIZE - resized[0]) / 2
        dy = (cls.IMAGE_SIZE - resized[1]) / 2

        return gain, resized, (round(dx - 0.1), round(dy - 0.1), round(dx + 0.1), round(dy + 0.1))

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks = [path for path in sorted(model_package_dir.glob("*_mpk.tar.gz")) if path.is_file()]
        if len(mpks) != 1:
            raise ValueError(f"expected one *_mpk.tar.gz in {model_package_dir}, found {len(mpks)}")

        return mpks[0]


@dataclass(frozen=True, eq=False)
class Vocabulary:
    """The built-in names, and per proposal level the float32 weight [features, names] and bias [names] of its
    vocabulary layer."""

    names: tuple[str, ...]
    weights: tuple[np.ndarray, ...]
    biases: tuple[np.ndarray, ...]


@dataclass(frozen=True, eq=False)
class Segmentations:
    """Owned float32 [N, 6] boxes [x1, y1, x2, y2, score, name_index] in whole source pixels, and per-box bool masks,
    mask i covering rows y1 to y2 and columns x1 to x2 of box i."""

    boxes: np.ndarray
    masks: tuple[np.ndarray, ...]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="image to segment")
    args = parser.parse_args(argv)

    if args.input.is_dir():
        parser.error(f"expected one image file, got directory: {args.input}")

    try:
        model = Yoloe26nSegPf(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with model:
        bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise SystemExit(f"could not read image: {args.input}")

        segmentations = model.infer(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    for (x1, y1, x2, y2, score, index), mask in zip(segmentations.boxes, segmentations.masks, strict=True):
        print(
            f"name={model.vocabulary.names[int(index)]} score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}] "
            f"mask_pixels={mask.sum()}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
