r"""Measure SegFormer-B0's semantic segmentation on ADE20K's validation split with its MPK on a board.

Run from /media/nvme/neat-tests/segformer_b0_ade_512 on a DevKit set up as in step 8 of docs/getting-started.md.

    ~/pyneat/bin/python models/segformer_b0_ade_512/scripts/accuracy.py \
        --mpk model=build/segformer_b0_ade_512/w8a8_mixed/model/segformer_b0_ade_512_w8a8_mixed_mpk.tar.gz \
        --dataset ade20k-val=/media/nvme/datasets/ade20k-val \
        --output results/accuracy

It writes results/accuracy/model-report.json. Add --limit 100 for a quick trial on a seeded subset.

Evaluation protocol, after SegFormer's ADE20K evaluation (https://github.com/NVlabs/SegFormer) and the SceneParse150
benchmark (https://github.com/CSAILVision/sceneparsing):

- Split: the 2,000 ADE20K validation images, one image with its label map per sample, drawn by `subset.sample`
  when `--limit` is set.
- Transforms: decode to RGB with Pillow ignoring EXIF orientation. Neat stretches each
  image to 512x512 and applies ImageNet normalization.
- Decoding: Neat decodes the 128x128 logits natively into a 1280x720 uint8 class-index map (0 to 149). Pillow
  nearest-neighbor sampling aligns each map to its label grid.
- Metrics: one confusion matrix accumulated over the split. Label 0 (unlabeled or other) is ignored and labels
  1 to 150 map to classes 0 to 149. mIoU is the mean, over the classes present in the labels or predictions, of
  each class's intersection over union.

inference.py's standalone CLI and performance.py read RGB inputs with OpenCV rather than Pillow, and
baseline_accuracy.py interpolates FP32 ONNX logits bilinearly to the 1280x720 class map before argmax.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from PIL import Image
from utils.accuracy_helpers import (
    RunnerQueue,
    log_progress,
    max_image_size,
    parse_args,
    parse_mpks,
    prefetched,
    save_report,
)

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import SegformerB0Ade512
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

DATASET = "ade20k-val"
SPLIT = "validation"
IMAGES = 2000
CLASS_COUNT = 150
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4


def load_dataset(directory: Path, limit: int | None) -> tuple[Path, list[Path], int]:
    """Pair validation images with label maps before drawing the seeded sample."""
    root = directory / DATASET if (directory / DATASET).is_dir() else directory
    available = sorted((root / "images" / SPLIT).glob("*.jpg"))
    labels = sorted((root / "annotations" / SPLIT).glob("*.png"))

    if [image.stem for image in available] != [label.stem for label in labels]:
        raise SystemExit(f"{root} does not pair each validation image with a label map")

    if len(available) != IMAGES:
        raise ValueError(f"expected all {IMAGES} ADE20K validation images, found {len(available)}")

    return root, subset.sample(available, limit), len(available)


def predict(model: SegformerB0Ade512, root: Path, images: Sequence[Path]) -> tuple[np.ndarray, float]:
    """Queue images on the model's configured runner, accumulate their confusion counts in order and time the loop.

    The runner returns results in push order, so each class map belongs to the oldest image in flight. Each map is
    scored as soon as it arrives, so the run never holds more maps than it has images in flight. The timed loop
    includes image and label loading, the runner build, inference and scoring.
    """

    def load_sample(image: Path) -> tuple[np.ndarray, np.ndarray]:
        # Keep the original orientation so the pixels line up with the label map.
        with Image.open(image) as source:
            frame = np.array(source.convert("RGB"), dtype=np.uint8)

        return frame, label_map(root, image)

    def collect() -> None:
        """Score the oldest queued class map."""
        nonlocal counts, count
        tensors, label = queue.pull()
        aligned = align_to_label(model.class_map(tensors), label.shape)
        counts += confusion(aligned, label)
        count += 1
        log_progress(count, len(images), started)

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    counts = np.zeros((CLASS_COUNT, CLASS_COUNT), np.int64)
    count = 0

    started = time.monotonic()
    with RunnerQueue(model.model, options) as queue:
        with contextlib.closing(prefetched(load_sample, images)) as samples:
            for image, (frame, label) in zip(images, samples, strict=True):
                tensor = model.frame_tensor(frame)
                if queue.full:
                    collect()
                queue.push(tensor, image.name, label)

        queue.close_input()
        while queue.in_flight:
            collect()

        elapsed = time.monotonic() - started

    return counts, elapsed


def label_map(root: Path, image: Path) -> np.ndarray:
    with Image.open(root / "annotations" / SPLIT / f"{image.stem}.png") as source:
        if source.mode != "L":
            raise ValueError(f"expected an 8-bit label map for {image.name}, got mode {source.mode}")

        return np.asarray(source)


def align_to_label(classes: np.ndarray, label_shape: tuple[int, int]) -> np.ndarray:
    """Align a uint8 class map to the label grid's (height, width) with Pillow nearest-neighbor sampling."""
    if classes.shape == label_shape:
        return classes

    height, width = label_shape
    resized = Image.fromarray(classes).resize((width, height), Image.Resampling.NEAREST)

    return np.asarray(resized, dtype=np.uint8)


def confusion(classes: np.ndarray, label: np.ndarray) -> np.ndarray:
    """The CLASS_COUNT x CLASS_COUNT counts of (true, predicted) classes over the labelled pixels."""
    if classes.shape != label.shape:
        raise ValueError(f"prediction {classes.shape} and label {label.shape} differ in size")

    if classes.size and (int(classes.min()) < 0 or int(classes.max()) >= CLASS_COUNT):
        raise ValueError(f"predicted class values must be 0 to {CLASS_COUNT - 1}")

    labelled = label > 0
    truth = label[labelled].astype(np.int64) - 1
    if truth.size and truth.max() >= CLASS_COUNT:
        raise ValueError(f"label values must be 0 to {CLASS_COUNT}")

    pairs = truth * CLASS_COUNT + classes[labelled].astype(np.int64)

    return np.bincount(pairs, minlength=CLASS_COUNT * CLASS_COUNT).reshape(CLASS_COUNT, CLASS_COUNT)


def evaluate(counts: np.ndarray) -> dict[str, float]:
    """mIoU over the classes present in the labels or predictions, and the labelled pixels' accuracy."""
    intersection = np.diag(counts).astype(np.float64)
    union = counts.sum(axis=0) + counts.sum(axis=1) - intersection
    present = union > 0

    return {
        "miou": float(np.mean(intersection[present] / union[present])),
        "pixel_accuracy": float(intersection.sum() / counts.sum()),
        "classes": int(present.sum()),
    }


def main(argv: list[str] | None = None) -> int:
    parser, args = parse_args(argv, __doc__, DATASET)
    mpk = parse_mpks(args.mpk)

    try:
        root, images, available = load_dataset(args.dataset, args.limit)
    except ValueError as error:
        parser.error(str(error))

    minimum = SegformerB0Ade512.FRAME_WIDTH, SegformerB0Ade512.FRAME_HEIGHT
    max_width, max_height = max_image_size(images, minimum)

    log(f"ADE20K image decoding and nearest-neighbor alignment with Pillow {Image.__version__}, NumPy {np.__version__}")

    with (
        model_package("segformer_b0_ade_512", {"model": mpk}) as model_package_dir,
        SegformerB0Ade512(model_package_dir, max_frame_width=max_width, max_frame_height=max_height) as model,
    ):
        counts, inference_seconds = predict(model, root, images)

    measured = evaluate(counts)
    save_report(
        args,
        DATASET,
        SPLIT,
        measured,
        (model.output_width, model.output_height),
        len(images),
        available,
        inference_seconds,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
