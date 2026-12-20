"""Segment objects in one image with YOLO26x-seg on a Modalix DevKit.

Activate the PyNeat environment and unzip the model package into seg/. Then run

    python inference.py --model-package-dir seg --input frame.jpg

Each line lists a detection scoring at least 0.25: the zero-based class index, the score, the box corners in image
pixels and the number of mask pixels.

The letterbox runs on the CPU with OpenCV, the MPK runs the network, and NumPy decodes its head outputs and masks.
"""

from __future__ import annotations

import argparse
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
# On the CPU, Ultralytics' crop_mask crops with rounded box bounds, applied as Python slices, for fewer masks than
# this, and with the exact bounds otherwise.
SLICED_CROP_LIMIT = 50
# The MPK returns bbox_0..2, class_logit_0..2 and mask_coeff_0..2, then mask_proto, all NHWC. Anchors are the
# grid-cell centres of each level, row-major from stride 8 to stride 32, as Ultralytics' make_anchors lays them out.
# They are float32, like the exported head's box arithmetic, so mask crop bounds round as Ultralytics' do.
GRIDS = [IMAGE_SIZE // stride for stride in STRIDES]
OUTPUT_SHAPES = [(1, size, size, channels) for channels in (4, CLASSES, MASK_CHANNELS) for size in GRIDS] + [
    (1, PROTO_SIZE, PROTO_SIZE, MASK_CHANNELS)
]
ANCHORS = np.concatenate(
    [np.stack(np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5), axis=-1).reshape(-1, 2) for size in GRIDS]
).astype(np.float32)
ANCHOR_STRIDES = np.repeat(np.float32(STRIDES), [size * size for size in GRIDS])[:, None]
# The CLI prints only confident detections. infer() returns every kept detection, as COCO scoring needs.
DISPLAY_SCORE = 0.25


class Yolo26xSeg:
    """Runs YOLO26x-seg instance segmentation on a Modalix DevKit.

    Attributes:
        model: pyneat.Model of the compiled network. It takes the letterboxed 640x640 float32 input from
            prepare_image() and returns the raw head outputs, which decode() turns into detections and masks.
    """

    # Ultralytics' end-to-end selection and validation settings: the best 300 anchor/class pairs scoring above 0.001.
    TOP_K = 300
    SCORE_THRESHOLD = 0.001
    # The decoder skips logits at or below this floor. They can never reach SCORE_THRESHOLD:
    LOGIT_FLOOR = -7.0  # sigmoid(-7) is about 0.00091.

    def __init__(self, model_package_dir: str | Path) -> None:
        """Loads the model package. The runner is built on the first infer() call.

        Args:
            model_package_dir: Directory created by unzipping the downloaded model package.
        """
        mpk = self._find_mpk(Path(model_package_dir))

        self.model = pyneat.Model(str(mpk))
        self._runner: Any | None = None

    def __enter__(self) -> Yolo26xSeg:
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
            outputs = [output.to_numpy(copy=False) for output in self._runner.run([tensor], timeout_ms=timeout_ms)]
        except Exception:
            # A failed run may leave the runner holding a frame, so the next call builds a fresh one.
            self.close()
            raise

        height, width = image_rgb.shape[:2]
        return self.decode(outputs, width, height)

    @staticmethod
    def prepare_image(image_rgb: np.ndarray) -> np.ndarray:
        """Letterbox an RGB image to 640x640 and scale it to [0, 1]: the HWC float32 input the MPK takes."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8 or not image_rgb.size:
            raise ValueError(f"expected a non-empty HWC uint8 RGB image, got {image_rgb.dtype} {image_rgb.shape}")

        return _letterbox(image_rgb).astype(np.float32) / np.float32(255)

    @classmethod
    def decode(cls, outputs: list[np.ndarray], width: int, height: int) -> Segmentations:
        """Select detections as the exported Ultralytics head does and map them and their masks onto the image.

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
        """Return the selected detections' boxes in the 640x640 input, scores, class indices and mask coefficients.

        Keeps the TOP_K anchors by best class score, then the TOP_K best anchor/class pairs among them that score
        above SCORE_THRESHOLD. Only logits above LOGIT_FLOOR are ranked, which leaves the selection unchanged.
        """
        shapes = [output.shape for output in outputs]
        if shapes != OUTPUT_SHAPES:
            raise ValueError(f"unexpected MPK outputs: {shapes}")

        distances = np.concatenate([output.reshape(-1, 4) for output in outputs[:3]])
        logits = np.concatenate([output.reshape(-1, CLASSES) for output in outputs[3:6]])
        coefficients = np.concatenate([output.reshape(-1, MASK_CHANNELS) for output in outputs[6:9]])
        best = logits.max(axis=1)
        # A NaN or +inf logit reaches its anchor's maximum. A -inf one scores 0 and is never kept.
        if not all(np.isfinite(values).all() for values in (distances, best, coefficients, outputs[9])):
            raise ValueError("MPK output contains non-finite values")

        live_anchors = np.flatnonzero(best > cls.LOGIT_FLOOR)
        anchors = live_anchors[_top(_sigmoid(best[live_anchors]), cls.TOP_K)]
        pair_logits = logits[anchors].ravel()
        live_pairs = np.flatnonzero(pair_logits > cls.LOGIT_FLOOR)
        scores = _sigmoid(pair_logits[live_pairs])
        picked = _top(scores, cls.TOP_K)
        picked = picked[scores[picked] > cls.SCORE_THRESHOLD]
        anchor, label = anchors[live_pairs[picked] // CLASSES], live_pairs[picked] % CLASSES

        # Box side distances are in grid cells: left and top from the anchor, then right and bottom.
        corners = np.hstack([ANCHORS[anchor] - distances[anchor, :2], ANCHORS[anchor] + distances[anchor, 2:]])

        return corners * ANCHOR_STRIDES[anchor], scores[picked], label, coefficients[anchor]

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        """Find the single YOLO26x-seg archive in the extracted package."""
        if not model_package_dir.is_dir():
            hint = ". Unzip the downloaded package first" if model_package_dir.suffix.lower() == ".zip" else ""
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}{hint}")

        mpks = sorted(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) == 1:
            mpk = mpks[0]
            # Build names contain no underscores, so the rest of the name after the model ID is the build.
            build = mpk.name.removesuffix("_mpk.tar.gz").removeprefix("yolo26x_seg_")
            if mpk.name.startswith("yolo26x_seg_") and build and "_" not in build and mpk.is_file():
                return mpk

        found = ", ".join(path.name for path in mpks) or "none"
        raise ValueError(f"expected one yolo26x_seg_<build>_mpk.tar.gz in {model_package_dir}, found {found}")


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


def _top(values: np.ndarray, count: int) -> np.ndarray:
    """Indices of the count largest values, largest first, ties in index order, like a stable descending sort."""
    chosen = np.arange(len(values))
    if len(values) > count:
        cutoff = np.partition(values, len(values) - count)[len(values) - count]
        above = np.flatnonzero(values > cutoff)
        chosen = np.sort(np.concatenate([above, np.flatnonzero(values == cutoff)[: count - len(above)]]))
    return chosen[np.argsort(-values[chosen], kind="stable")]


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
        model = Yolo26xSeg(args.model_package_dir)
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
