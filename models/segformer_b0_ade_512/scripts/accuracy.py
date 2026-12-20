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
fp32_baseline_accuracy.py interpolates FP32 ONNX logits bilinearly to each label map's original size before argmax.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import model_report
import numpy as np
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from PIL import Image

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
# Pillow releases the GIL while decoding, so workers can load images and labels while the MPK runs.
WORKERS = 4
PREFETCH = 8
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4
PULL_TIMEOUT_MS = 120_000


def parse_args(argv: list[str] | None) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", type=parse_dataset, required=True, help=f"{DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", type=Path, help="package resource directory (license only)")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")

    return parser, parser.parse_args(argv)


def parse_mpks(values: list[str]) -> Path:
    if len(values) != 1 or not values[0].startswith("model=") or values[0] == "model=":
        raise SystemExit("--mpk must name exactly model=<path>")

    return Path(values[0].removeprefix("model="))


def parse_dataset(value: str) -> Path:
    dataset_id, _, path = value.partition("=")
    if dataset_id != DATASET or not path:
        raise argparse.ArgumentTypeError(f"--dataset must name {DATASET}=<directory>")

    return Path(path)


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


def max_image_size(images: Sequence[Path], minimum: tuple[int, int]) -> tuple[int, int]:
    """Return the width and height needed for all images, starting at the model's input capacity."""
    max_width, max_height = minimum
    for image in images:
        with Image.open(image) as source:
            width, height = source.size
        max_width, max_height = max(max_width, width), max(max_height, height)

    return max_width, max_height


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))

        while pending:
            yield pending.popleft().result()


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
        image, label, _ = in_flight[0]
        sample = runner.pull(PULL_TIMEOUT_MS)
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no result for {image.name} within {PULL_TIMEOUT_MS} ms")

        # The runner has consumed the tensor once its result arrives.
        in_flight.popleft()
        classes = model.class_map(sample.tensors)
        aligned = align_to_label(classes, label.shape)
        nonlocal counts, count
        counts += confusion(aligned, label)
        count += 1
        if count == 1 or count % 250 == 0 or count == total:
            ms_per_image = (time.monotonic() - started) * 1000 / count
            log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    counts = np.zeros((CLASS_COUNT, CLASS_COUNT), np.int64)
    in_flight = deque()
    total = len(images)
    count = 0
    runner = None

    started = time.monotonic()
    try:
        with contextlib.closing(prefetched(load_sample, images)) as samples:
            for image, (frame, label) in zip(images, samples, strict=True):
                tensor = model.frame_tensor(frame)
                if runner is None:
                    runner = model.model.build([tensor], run_options=options)

                if len(in_flight) == QUEUE_DEPTH:
                    collect()

                if not runner.push([tensor]):
                    raise RuntimeError(f"the runner rejected {image.name}")
                in_flight.append((image, label, tensor))

        if runner is not None:
            runner.close_input()
            while in_flight:
                collect()

        elapsed = time.monotonic() - started
    finally:
        if runner is not None:
            runner.close()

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


def save_report(
    args: argparse.Namespace,
    measured: dict[str, float],
    model: SegformerB0Ade512,
    evaluated: int,
    available: int,
    inference_seconds: float,
) -> None:
    """Write model-report.json and print the rounded metrics as the last line on stdout."""
    protocol = (
        "Neat preprocessing (512x512 stretch, ImageNet), single scale, native semantic decode to "
        f"{model.output_width}x{model.output_height}, nearest-neighbor resize to label size"
    )
    report = model_report.from_accuracy(
        {
            DATASET: {
                "metrics": {"miou": measured["miou"]},
                "split": SPLIT,
                "evaluated_samples": evaluated,
                "available_samples": available,
                "details": {
                    "pixel_accuracy": round(measured["pixel_accuracy"], 4),
                    "classes_present": measured["classes"],
                    "protocol": protocol,
                    "inference_seconds": round(inference_seconds, 1),
                },
            },
        }
    )
    report.save(args.output)

    rounded = {"miou": round(measured["miou"], 4), "pixel_accuracy": round(measured["pixel_accuracy"], 4)}
    print(json.dumps(rounded))


def main(argv: list[str] | None = None) -> int:
    parser, args = parse_args(argv)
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

    save_report(args, measured, model, len(images), available, inference_seconds)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
