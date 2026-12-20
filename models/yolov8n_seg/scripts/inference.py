"""Segment objects in one image with YOLOv8n-seg on a Modalix DevKit.

Activate the PyNeat environment and unzip the model package into seg/. Then run

    python inference.py --model-package-dir seg --input frame.jpg

Each line lists a detection scoring at least 0.25: the zero-based class index, the score, the box corners in image
pixels and the number of mask pixels.

The letterbox runs on the CPU with OpenCV, the MPK runs the network, and NumPy decodes its head outputs and masks.
The w8a8 build stops at the MLA's int8 heads, and NumPy dequantizes them with the scale and zero point each output
tensor carries. Other builds return float32 heads.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# The host baseline decodes with this class without loading a DevKit model.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None

IMAGE_SIZE = 640
FILL = 114
CLASSES = 80
MASK_CHANNELS = 32
PROTO_SIZE = IMAGE_SIZE // 4
STRIDES = (8, 16, 32)
# Each box edge is a distribution over REG_MAX bins. Its expected bin is the edge distance in cells.
REG_MAX = 16
# Ultralytics offsets each class's boxes by this many pixels, so one NMS pass never compares two classes.
CLASS_OFFSET = 7680
# On the CPU, Ultralytics' crop_mask crops with rounded box bounds, applied as Python slices, for fewer masks than
# this, and with the exact bounds otherwise.
SLICED_CROP_LIMIT = 50
# The MPK returns bbox_0..2, class_logit_0..2, mask_coeff_0..2, then mask_proto, all NHWC. Anchors are cell centres,
# row-major from stride 8 to 32. They are float32, so mask crop bounds round as Ultralytics' do.
GRIDS = [IMAGE_SIZE // stride for stride in STRIDES]
OUTPUT_SHAPES = [(1, size, size, channels) for channels in (4 * REG_MAX, CLASSES, MASK_CHANNELS) for size in GRIDS] + [
    (1, PROTO_SIZE, PROTO_SIZE, MASK_CHANNELS)
]
ANCHORS = np.concatenate(
    [np.stack(np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5), axis=-1).reshape(-1, 2) for size in GRIDS]
).astype(np.float32)
ANCHOR_STRIDES = np.repeat(np.float32(STRIDES), [size * size for size in GRIDS])[:, None]
BINS = np.arange(REG_MAX, dtype=np.float32)
# The w8a8 build returns int8 heads that dequantize exactly on the CPU, so its model skips the A65 dequantization.
INT8_HEADS_ARCHIVE = "yolov8n_seg_w8a8_mpk.tar.gz"
# The CLI prints only confident detections. infer() returns every kept detection, as COCO scoring needs.
DISPLAY_SCORE = 0.25


class Yolov8nSeg:
    """Runs YOLOv8n-seg instance segmentation on a Modalix DevKit.

    Attributes:
        model: pyneat.Model of the compiled network. It takes the letterboxed 640x640 float32 input from
            prepare_image() and returns the raw head outputs, which head_output() reads, dequantize() turns into
            float32 and decode() turns into detections and masks.
        int8_heads: Whether model ends at the MLA and returns int8 heads, as the w8a8 build does.
    """

    # Ultralytics' COCO validation settings: keep every class score above 0.001 (several classes per box), then
    # class-aware NMS at IoU 0.7 over at most 30,000 candidates, keeping at most 300 detections per image.
    SCORE_THRESHOLD = 0.001
    NMS_IOU_THRESHOLD = 0.7
    MAX_CANDIDATES = 30_000
    TOP_K = 300
    # The decoder skips the sigmoid of logits at or below this floor. They can never exceed SCORE_THRESHOLD.
    LOGIT_FLOOR = math.log(SCORE_THRESHOLD / (1 - SCORE_THRESHOLD))

    def __init__(self, model_package_dir: str | Path) -> None:
        """Loads the model package. The runner is built on the first infer() call.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
        """
        mpk = self._find_mpk(Path(model_package_dir))

        # Staging can link the archive under a temporary name. Its original name selects the output type.
        filename = mpk.resolve().name
        if filename not in {INT8_HEADS_ARCHIVE, "yolov8n_seg_w16a16_mpk.tar.gz"}:
            raise ValueError(f"Keep the original YOLOv8n Seg MPK filename so the output type is known: {filename}")
        self.int8_heads = filename == INT8_HEADS_ARCHIVE
        if self.int8_heads:
            options = pyneat.ModelOptions()
            terminal = pyneat.InferenceTerminalPolicy()
            terminal.mla_only = True
            options.inference_terminal = terminal
            self.model = pyneat.Model(str(mpk), options)
        else:
            self.model = pyneat.Model(str(mpk))
        self._runner: Any | None = None

    def __enter__(self) -> Yolov8nSeg:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the runner and keep the configured model available for benchmarking."""
        runner, self._runner = self._runner, None
        if runner is not None:
            runner.close()

    def infer(self, image_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> Segmentations:
        """Runs one synchronous pass on an RGB image.

        Args:
            image_rgb: HWC uint8 RGB image of any size.
            timeout_ms: Per-call inference timeout in milliseconds.

        Returns:
            The detections and their masks in image pixels, best score first.
        """
        tensor = pyneat.Tensor.from_numpy(self.prepare_image(image_rgb), copy=True)
        if self._runner is None:
            self._runner = self.model.build([tensor])

        try:
            outputs = self._runner.run([tensor], timeout_ms=timeout_ms)
        except Exception:
            # A failed run may leave the runner holding a frame, so the next call builds a fresh one.
            self.close()
            raise

        # The heads are borrowed from the runner's buffers until decode() returns owned results.
        heads = [self.dequantize(*self.head_output(output, copy=False)) for output in outputs]
        height, width = image_rgb.shape[:2]
        return self.decode(heads, width, height)

    @staticmethod
    def prepare_image(image_rgb: np.ndarray) -> np.ndarray:
        """Letterbox an RGB image to 640x640 and scale it to [0, 1]: the HWC float32 input the MPK takes."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8 or not image_rgb.size:
            raise ValueError(f"expected a non-empty HWC uint8 RGB image, got {image_rgb.dtype} {image_rgb.shape}")

        return _letterbox(image_rgb).astype(np.float32) / np.float32(255)

    @classmethod
    def decode(cls, outputs: list[np.ndarray], width: int, height: int) -> Segmentations:
        """Select detections as Ultralytics' COCO validation does and map them and their masks onto the image.

        Args:
            outputs: The ten raw head outputs of one inference, in MPK order.
            width: Width of the original image in pixels.
            height: Height of the original image in pixels.
        """
        boxes, scores, labels, coefficients = cls._select(outputs)
        masks = _instance_masks(outputs[9][0], boxes, coefficients, width, height)

        return Segmentations(
            boxes=_owned(_image_boxes(boxes, width, height), np.float64),
            scores=_owned(scores, np.float64),
            class_ids=_owned(labels, np.int64),
            masks=tuple(masks),
        )

    @classmethod
    def _select(cls, outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return the kept detections' boxes in the 640x640 input, scores, class indices and mask coefficients.

        Keeps every anchor/class pair scoring above SCORE_THRESHOLD, the MAX_CANDIDATES best of them, then runs
        class-aware NMS keeping at most TOP_K.
        """
        shapes = [output.shape for output in outputs]
        if shapes != OUTPUT_SHAPES:
            raise ValueError(f"unexpected MPK outputs: {shapes}")

        distributions = np.concatenate([output.reshape(-1, 4 * REG_MAX) for output in outputs[:3]])
        logits = np.concatenate([output.reshape(-1, CLASSES) for output in outputs[3:6]])
        coefficients = np.concatenate([output.reshape(-1, MASK_CHANNELS) for output in outputs[6:9]])
        if not all(np.isfinite(values).all() for values in (distributions, logits, coefficients, outputs[9])):
            raise ValueError("MPK output contains non-finite values")

        anchor, label = np.nonzero(logits > cls.LOGIT_FLOOR)
        scores = _sigmoid(logits[anchor, label])
        live = scores > cls.SCORE_THRESHOLD
        anchor, label, scores = anchor[live], label[live], scores[live]
        if len(scores) > cls.MAX_CANDIDATES:
            best = np.argsort(-scores, kind="stable")[: cls.MAX_CANDIDATES]
            anchor, label, scores = anchor[best], label[best], scores[best]

        if not len(scores):
            return np.zeros((0, 4), np.float32), scores, label, np.zeros((0, MASK_CHANNELS), np.float32)

        # Decode each distinct candidate anchor once. Several classes can share it.
        unique, inverse = np.unique(anchor, return_inverse=True)
        distances = _edge_distances(distributions[unique])[inverse]
        corners = np.hstack([ANCHORS[anchor] - distances[:, :2], ANCHORS[anchor] + distances[:, 2:]])
        corners *= ANCHOR_STRIDES[anchor]
        kept = _nms(_class_aware(corners, label), scores, cls.NMS_IOU_THRESHOLD, cls.TOP_K)

        return corners[kept], scores[kept], label[kept], coefficients[anchor[kept]]

    @staticmethod
    def head_output(tensor: Any, *, copy: bool) -> tuple[np.ndarray, tuple[float, int] | None]:
        """Return one head output's values and, for an int8 head, its per-tensor scale and zero point.

        A float32 head has no quantization. Both parts pickle, so a decoder process can dequantize the int8 values.

        Raises:
            ValueError: The head is neither float32 nor int8, or its quantization is missing, per-channel or
                malformed.
        """
        values = tensor.to_numpy(copy=copy)
        if values.dtype == np.float32:
            return values, None
        if values.dtype != np.int8:
            raise ValueError(f"unsupported MPK output dtype {values.dtype}")

        quant = getattr(tensor.semantic, "quant", None)
        if quant is None:
            raise ValueError("int8 MPK output carries no quantization")
        if quant.axis != -1 or len(quant.scales) > 1 or len(quant.zero_points) > 1:
            raise ValueError(f"unsupported per-channel quantization on axis {quant.axis}")

        scale, zero_point = float(quant.scale), int(quant.zero_point)
        if not (math.isfinite(scale) and scale > 0 and -128 <= zero_point <= 127):
            raise ValueError(f"invalid int8 quantization: scale {scale}, zero point {zero_point}")

        return values, (scale, zero_point)

    @staticmethod
    def dequantize(values: np.ndarray, quantization: tuple[float, int] | None) -> np.ndarray:
        """Return float32 head values: float32 values unchanged, int8 ones as (q - zero_point) * (1 / scale).

        Neat's scale counts quantization steps per unit, so the value divides by it. Multiplying by its float32
        reciprocal, after a float32 subtraction that cannot wrap, matches Core's dequantization bit for bit.
        """
        if quantization is None:
            return values

        scale, zero_point = quantization
        dequantized = np.subtract(values, np.float32(zero_point), dtype=np.float32)
        dequantized *= np.float32(1) / np.float32(scale)
        return dequantized

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        """Find the single YOLOv8n-seg archive in the extracted package."""
        if not model_package_dir.is_dir():
            hint = ". Unzip the downloaded package first" if model_package_dir.suffix.lower() == ".zip" else ""
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}{hint}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) == 1:
            mpk = mpks[0]
            # Build names contain no underscores, so the rest of the name after the model ID is the build.
            build = mpk.name.removesuffix("_mpk.tar.gz").removeprefix("yolov8n_seg_")
            if mpk.name.startswith("yolov8n_seg_") and build and "_" not in build and mpk.is_file():
                return mpk

        found = ", ".join(path.name for path in mpks) or "none"
        raise ValueError(f"expected one yolov8n_seg_<build>_mpk.tar.gz in {model_package_dir}, found {found}")


@dataclass(frozen=True, eq=False)
class Segmentations:
    """Detections in one image, best score first. Every array is owned and read-only.

    Attributes:
        boxes: float64 (N, 4) x1, y1, x2, y2 in image pixels, clipped to the image.
        scores: float64 (N,) class confidence from 0 to 1.
        class_ids: int64 (N,) zero-based class indices in COCO category-ID order.
        masks: One InstanceMask per detection, in the same order.
    """

    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    masks: tuple[InstanceMask, ...]


@dataclass(frozen=True, eq=False)
class InstanceMask:
    """One detection's mask over the image region its crop box covers. Pixels outside the region are unset.

    Attributes:
        left: Image column of pixels[:, 0].
        top: Image row of pixels[0].
        pixels: Read-only bool (rows, columns) array, empty when no image pixel can be set.
    """

    left: int
    top: int
    pixels: np.ndarray


def _letterbox_geometry(width: int, height: int) -> tuple[float, tuple[int, int], tuple[int, int, int, int]]:
    """Return Ultralytics' LetterBox gain, resized (width, height) and (left, top, right, bottom) padding."""
    gain = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    resized = (round(width * gain), round(height * gain))
    pad_x, pad_y = (IMAGE_SIZE - resized[0]) / 2, (IMAGE_SIZE - resized[1]) / 2
    # The 0.1 offsets put an odd padding pixel on the right or bottom, as Ultralytics does.
    return gain, resized, (round(pad_x - 0.1), round(pad_y - 0.1), round(pad_x + 0.1), round(pad_y + 0.1))


def _letterbox(image: np.ndarray) -> np.ndarray:
    """Scale an RGB image to fit IMAGE_SIZE, up or down, and pad it to a centered square, as calibration.py does."""
    height, width = image.shape[:2]
    _, resized, (left, top, right, bottom) = _letterbox_geometry(width, height)
    if resized != (width, height):
        image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)

    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(FILL, FILL, FILL))


def _resize_sources(source: int, target: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return torch's bilinear resize (align_corners=False) from source to target pixels along one axis.

    For each target pixel: the lower and upper source index and the upper one's weight. The upper index equals the
    lower one where that weight is zero. Positions are computed in float32, as torch does for float32 tensors.
    """
    scale = np.float32(source) / np.float32(target)
    position = scale * (np.arange(target, dtype=np.float32) + np.float32(0.5)) - np.float32(0.5)
    position = np.maximum(position, np.float32(0))
    lower = np.minimum(np.floor(position).astype(np.int64), source - 1)
    weight = np.clip(position - lower, 0, 1).astype(np.float32)
    upper = np.where(weight > 0, np.minimum(lower + 1, source - 1), lower)
    return lower, upper, weight


# The prototype rows (and columns) that each frame row (and column) samples when upsampled 4x to 640x640.
PROTO_LOWER, PROTO_UPPER, _ = _resize_sources(PROTO_SIZE, IMAGE_SIZE)


def _image_boxes(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Map x1, y1, x2, y2 boxes from the letterboxed input onto the original image and clip them to it."""
    gain, _, (left, top, _, _) = _letterbox_geometry(width, height)
    mapped = (np.asarray(boxes, dtype=np.float64) - [left, top, left, top]) / gain
    mapped[:, 0::2] = mapped[:, 0::2].clip(0, width)
    mapped[:, 1::2] = mapped[:, 1::2].clip(0, height)
    return mapped


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))


def _edge_distances(distributions: np.ndarray) -> np.ndarray:
    """Return the left, top, right and bottom distances in cells: the expected bin of each edge's softmax."""
    logits = distributions.reshape(-1, 4, REG_MAX).astype(np.float32)
    weights = np.exp(logits - logits.max(axis=2, keepdims=True))
    return (weights / weights.sum(axis=2, keepdims=True)) @ BINS


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one x1, y1, x2, y2 box with each of boxes."""
    width = (np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])).clip(0)
    height = (np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])).clip(0)
    overlap = width * height
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return overlap / (area + areas - overlap + 1e-9)


def _class_aware(corners: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Offset each class's boxes by CLASS_OFFSET, in float32 as Ultralytics does, so one NMS pass never compares two
    classes. At these offsets float32 rounds a high class's coordinates (to 1/16 pixel from class 69), which decides
    some overlaps near the IoU threshold the way Ultralytics' NMS does."""
    return corners + (labels * CLASS_OFFSET).astype(np.float32)[:, None]


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float, limit: int) -> np.ndarray:
    """Greedy NMS like torchvision: indices of at most limit kept boxes, best first, dropping overlaps above
    iou_threshold."""
    order = np.argsort(-scores, kind="stable")
    kept = []
    while len(order) and len(kept) < limit:
        best, order = order[0], order[1:]
        kept.append(best)
        order = order[_iou(boxes[best], boxes[order]) <= iou_threshold]
    return np.array(kept, dtype=np.int64)


def _crop_bounds(boxes: np.ndarray) -> np.ndarray:
    """Return the [x0, y0, x1, y1) pixel range of the 640x640 frame that Ultralytics' crop_mask keeps per box."""
    if len(boxes) < SLICED_CROP_LIMIT:
        # Rounded bounds as Python slice ends: a negative bound counts from the far edge of the frame.
        bounds = np.round(boxes).astype(np.int64)
        bounds = np.where(bounds < 0, IMAGE_SIZE + bounds, bounds)
    else:
        # Pixel index i is kept where x1 <= i < x2.
        bounds = np.ceil(boxes).astype(np.int64)
    return bounds.clip(0, IMAGE_SIZE)


def _frame_mask(proto: np.ndarray, coefficients: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Return the binary mask of one detection over frame rows y0:y1 and columns x0:x1.

    Equals Ultralytics' process_mask_native there: the prototype mix, upsampled bilinearly to 640x640, then
    positive. Only the prototype window that the region samples is mixed and upsampled. OpenCV's bilinear resize
    uses torch's pixel centers (align_corners=False), so frame row y is row y - 4 * r0 of the upsampled window.
    """
    r0, r1 = PROTO_LOWER[y0], PROTO_UPPER[y1 - 1] + 1
    c0, c1 = PROTO_LOWER[x0], PROTO_UPPER[x1 - 1] + 1
    mixed = proto[r0:r1, c0:c1] @ coefficients
    upsampled = cv2.resize(mixed, (4 * (c1 - c0), 4 * (r1 - r0)), interpolation=cv2.INTER_LINEAR)
    return upsampled[y0 - 4 * r0 : y1 - 4 * r0, x0 - 4 * c0 : x1 - 4 * c0] > 0


def _instance_masks(
    proto: np.ndarray, boxes: np.ndarray, coefficients: np.ndarray, width: int, height: int
) -> list[InstanceMask]:
    """Return each detection's mask on the original image, as Ultralytics computes it.

    Ultralytics' scale_masks crops the frame by the top padding at the top and bottom and by the left padding at
    the left and right, then resizes the binary mask bilinearly to the image and truncates it to uint8. A pixel
    is therefore set only where every frame pixel it samples with a nonzero weight is set. Each mask is computed
    only over its crop box, outside which it is zero, so memory follows the box areas rather than the image size.
    """
    _, _, (left, top, _, _) = _letterbox_geometry(width, height)
    row_lower, row_upper, _ = _resize_sources(IMAGE_SIZE - 2 * top, height)
    column_lower, column_upper, _ = _resize_sources(IMAGE_SIZE - 2 * left, width)
    row_lower, row_upper = row_lower + top, row_upper + top
    column_lower, column_upper = column_lower + left, column_upper + left
    bounds = _crop_bounds(boxes)
    # Image rows and columns whose samples all fall inside each crop box. The sources rise monotonically.
    spans = zip(
        np.searchsorted(row_lower, bounds[:, 1]),
        np.searchsorted(row_upper, bounds[:, 3]),
        np.searchsorted(column_lower, bounds[:, 0]),
        np.searchsorted(column_upper, bounds[:, 2]),
    )

    masks = []
    for (x0, y0, x1, y1), mix, (r0, r1, c0, c1) in zip(bounds, coefficients, spans):
        if r0 < r1 and c0 < c1:
            region = _frame_mask(proto, mix, x0, y0, x1, y1)
            rows = region[row_lower[r0:r1] - y0] & region[row_upper[r0:r1] - y0]
            pixels = rows[:, column_lower[c0:c1] - x0] & rows[:, column_upper[c0:c1] - x0]
            masks.append(InstanceMask(left=int(c0), top=int(r0), pixels=_owned(pixels, np.bool_)))
        else:
            masks.append(InstanceMask(left=0, top=0, pixels=_owned(np.zeros((0, 0)), np.bool_)))

    return masks


def _owned(values: np.ndarray, dtype: Any) -> np.ndarray:
    array = np.array(values, dtype=dtype, order="C", copy=True)
    array.setflags(write=False)
    return array


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="one image file")
    args = parser.parse_args(argv)

    try:
        model = Yolov8nSeg(args.model_package_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    image = _read_rgb(args.input)

    with model:
        segmentations = model.infer(image)

    for index in np.flatnonzero(segmentations.scores >= DISPLAY_SCORE):
        x1, y1, x2, y2 = segmentations.boxes[index]
        class_id = segmentations.class_ids[index]
        score = segmentations.scores[index]
        mask_pixels = int(segmentations.masks[index].pixels.sum())
        print(
            f"class={class_id} score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}] "
            f"mask_pixels={mask_pixels}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
