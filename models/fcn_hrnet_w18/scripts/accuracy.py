"""Measure FCN-HRNet-W18's semantic segmentation on ADE20K's validation split with its MPK on a board.

See docs/getting-started.md for DevKit setup and accuracy commands.

Evaluation protocol, after MMSegmentation's ADE20K evaluation (https://github.com/open-mmlab/mmsegmentation) and the
SceneParse150 benchmark (https://github.com/CSAILVision/sceneparsing):

- Split: the 2,000 ADE20K validation images, one image with its label map per sample, drawn by `subset.sample`
  when `--limit` is set.
- Transforms: decode to RGB with Pillow ignoring EXIF orientation. Neat stretches each image to 512x512 and applies
  ImageNet normalization.
- Decoding: Neat decodes the 128x128 logits natively into a 1280x720 uint8 class-index map (0 to 149). Pillow
  nearest-neighbor sampling aligns each map to its label grid.
- Metrics: one confusion matrix accumulated over the split. Label 0 (unlabeled or other) is ignored and labels
  1 to 150 map to classes 0 to 149. mIoU is the mean over present classes of each class's intersection over union.
"""

# Copied from models/segformer_b0_ade_512/scripts/accuracy.py

from __future__ import annotations

import contextlib
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from model_report.accuracy import (
    RunnerQueue,
    log_progress,
    parse_accuracy_args,
    parse_mpk,
    prefetched,
    save_accuracy_report,
)
from PIL import Image
from utils.accuracy_helpers import max_image_size

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import FcnHrnetW18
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


def predict(model: FcnHrnetW18, root: Path, images: Sequence[Path]) -> tuple[np.ndarray, float]:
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
        nonlocal counts, count
        (_, label), sample = queue.pull()
        aligned = align_to_label(model.class_map(sample.tensors), label.shape)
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
                queue.push(tensor, (image.name, label))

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
    args = parse_accuracy_args(__doc__, argv)
    if args.dataset_id != DATASET:
        raise SystemExit(f"--dataset must name {DATASET}=<directory>")

    mpk = parse_mpk(args.mpk)
    root, images, available = load_dataset(args.dataset_dir, args.limit)

    minimum = FcnHrnetW18.FRAME_WIDTH, FcnHrnetW18.FRAME_HEIGHT
    max_width, max_height = max_image_size(images, minimum)

    log(f"ADE20K image decoding and nearest-neighbor alignment with Pillow {Image.__version__}, NumPy {np.__version__}")

    with (
        model_package("fcn_hrnet_w18", {"model": mpk}) as model_package_dir,
        FcnHrnetW18(model_package_dir, max_frame_width=max_width, max_frame_height=max_height) as model,
    ):
        counts, inference_seconds = predict(model, root, images)

    measured = evaluate(counts)
    protocol = (
        "Neat preprocessing (512x512 stretch, ImageNet), single scale, native semantic decode to "
        f"{model.output_width}x{model.output_height}, nearest-neighbor resize to label size"
    )
    save_accuracy_report(
        args.output,
        DATASET,
        {"miou": measured["miou"]},
        split=SPLIT,
        evaluated_samples=len(images),
        available_samples=available,
        details={
            "pixel_accuracy": round(measured["pixel_accuracy"], 4),
            "classes_present": measured["classes"],
            "protocol": protocol,
            "inference_seconds": round(inference_seconds, 1),
        },
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
