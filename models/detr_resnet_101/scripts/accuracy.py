r"""Score one compiled DETR ResNet-101 MPK on COCO val2017 and save its accuracy report.

Set up the DevKit as in step 8 of docs/getting-started.md, then run from /media/nvme/neat-tests/detr_resnet_101:

    ~/pyneat/bin/python models/detr_resnet_101/scripts/accuracy.py \
        --mpk model=build/detr_resnet_101/w8a8_mixed/model/detr_resnet_101_w8a8_mixed_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/accuracy

It writes results/accuracy/model-report.json.

Evaluation protocol, after DETR's COCO evaluation (https://github.com/facebookresearch/detr) and the COCO detection
evaluation (https://cocodataset.org/#detection-eval):

- Split: COCO 2017 val, one image per sample, drawn by `subset.sample` when `--limit` is set.
- Transforms: decode to RGB with Pillow ignoring EXIF orientation, as the annotations do. Neat stretches each
  image to the 640x640 input and applies ImageNet normalization.
- Decoding: Neat's DETR box decoder keeps every one of the 100 queries above 0.0, as DETR's own evaluation scores
  them, in original image pixels. The class index is the COCO category ID.
- Metrics: COCOeval bbox AP and AR at maxDets 1, 10 and 100, over every sampled image, including images without
  a detection.
- Deviation: DETR resizes the shorter side to 800 pixels, at most 1333 on the longer side. Here every image is
  stretched to the fixed 640x640 input that `infer()` uses.
"""

# Copied from models/detr_resnet_50/scripts/accuracy.py

from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import model_report
import numpy as np
from faster_coco_eval import COCO, COCOeval_faster
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from PIL import Image, features

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import DetrResnet101
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

ANNOTATIONS = "annotations/instances_val2017.json"
IMAGES = "val2017"
# Metric name in model.yaml -> COCOeval_faster.stats_as_dict label. With maxDets [1, 10, 100], AR_all,
# AR_second and AR_third are the recall at 1, 10 and 100 detections per image.
METRICS = {
    "coco_map": "AP_all",
    "coco_ap50": "AP_50",
    "coco_ap75": "AP_75",
    "coco_ap_small": "AP_small",
    "coco_ap_medium": "AP_medium",
    "coco_ap_large": "AP_large",
    "coco_ar1": "AR_all",
    "coco_ar10": "AR_second",
    "coco_ar100": "AR_third",
    "coco_ar_small": "AR_small",
    "coco_ar_medium": "AR_medium",
    "coco_ar_large": "AR_large",
}
MAX_DETECTIONS = [1, 10, 100]
# Images decode on worker threads while the MPK runs. Pillow releases the GIL while it decodes.
WORKERS = 4
PREFETCH = 8
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4
PULL_TIMEOUT_MS = 120_000


def read_rgb(path: Path, record: dict) -> np.ndarray:
    """Decode an original image to HWC uint8 RGB with Pillow, without EXIF rotation, like COCO's annotations."""
    try:
        with Image.open(path) as image:
            rgb = np.array(image.convert("RGB"))
    except OSError as error:
        raise SystemExit(f"could not read image: {path}") from error

    if rgb.shape[:2] != (record["height"], record["width"]):
        raise SystemExit(
            f"{path} is {rgb.shape[1]}x{rgb.shape[0]}, but its annotations say {record['width']}x{record['height']}"
        )

    return rgb


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))

        while pending:
            yield pending.popleft().result()


def coco_rows(boxes: np.ndarray, image_id: int) -> np.ndarray:
    """Convert float32 [x1, y1, x2, y2, score, class_id] boxes into COCO [image_id, x, y, w, h, score, category]."""
    x1, y1, x2, y2, scores, labels = boxes.astype(np.float64).T
    ids = np.full(len(boxes), image_id)

    return np.column_stack((ids, x1, y1, x2 - x1, y2 - y1, scores, labels))


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if not args.dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")
    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str]) -> Path:
    if len(values) != 1 or not values[0].startswith("model=") or values[0] == "model=":
        raise SystemExit("--mpk must name exactly model=<path>")

    return Path(values[0].removeprefix("model="))


def load_dataset(dataset_dir: Path, limit: int | None) -> tuple[COCO, list[int], int]:
    """Return the ground truth, the sampled image IDs, and the available count."""
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset_dir / ANNOTATIONS))

    available = sorted(ground_truth.getImgIds())
    image_ids = subset.sample(available, limit)

    return ground_truth, image_ids, len(available)


def predict(model: DetrResnet101, image_dir: Path, records: list[dict]) -> tuple[np.ndarray, float]:
    """Queue images on the model's configured runner, collect rows in dataset order and time the loop.

    The runner returns results in push order, so each result belongs to the oldest image in flight.
    The timed loop includes image loading, the runner build, inference and decoding.
    """

    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        return read_rgb(path, record)

    def collect() -> None:
        image_id = in_flight[0][0]
        sample = runner.pull(PULL_TIMEOUT_MS)
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no result for image {image_id} within {PULL_TIMEOUT_MS} ms")

        # The runner has consumed the tensor once its result arrives.
        in_flight.popleft()
        boxes = model.detections(sample.tensors)
        rows.append(coco_rows(boxes, image_id))

        count = len(rows)
        if count == 1 or count % 250 == 0 or count == total:
            ms_per_image = (time.monotonic() - started) * 1000 / count
            log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    rows = []
    in_flight = deque()
    total = len(records)
    runner = None

    started = time.monotonic()
    try:
        with contextlib.closing(prefetched(load_image, records)) as images:
            for record, image in zip(records, images, strict=True):
                tensor = model.frame_tensor(image)
                if runner is None:
                    runner = model.model.build([tensor], run_options=options)

                if len(in_flight) == QUEUE_DEPTH:
                    collect()

                if not runner.push([tensor]):
                    raise RuntimeError(f"the runner rejected image {record['id']}")
                in_flight.append((record["id"], tensor))

        if runner is not None:
            runner.close_input()
            while in_flight:
                collect()

        elapsed = time.monotonic() - started
    finally:
        if runner is not None:
            runner.close()

    if not any(len(row) for row in rows):
        raise SystemExit("the model produced no detections")

    detections = np.concatenate(rows)

    return detections, elapsed


def coco_stats(scorer: COCOeval_faster) -> dict[str, float]:
    """Return every declared metric by its COCOeval label; COCOeval reports -1 for an empty object-size range."""
    if list(scorer.params.maxDets) != MAX_DETECTIONS:
        raise ValueError(f"expected COCOeval maxDets {MAX_DETECTIONS}, got {scorer.params.maxDets}")

    labelled = scorer.stats_as_dict
    stats = {name: float(labelled[label]) for name, label in METRICS.items()}

    empty = [name for name, value in stats.items() if value < 0]
    if empty:
        raise SystemExit(f"no ground-truth objects to score for: {', '.join(empty)}")

    return stats


def evaluate(ground_truth: COCO, detections: np.ndarray, image_ids: list[int]) -> tuple[dict[str, float], float]:
    """Score COCO result rows on the sampled images, including those with no detection."""
    started = time.monotonic()
    with contextlib.redirect_stdout(io.StringIO()):
        results = ground_truth.loadRes(detections)

    scorer = COCOeval_faster(ground_truth, results, "bbox", print_function=log)
    scorer.params.imgIds = image_ids
    scorer.evaluate()
    scorer.accumulate()
    scorer.summarize()

    stats = coco_stats(scorer)
    scoring_seconds = time.monotonic() - started

    return stats, scoring_seconds


def save_report(
    args: argparse.Namespace, stats: dict[str, float], evaluated: int, available: int, details: dict
) -> None:
    """Save model-report.json and print the rounded metrics as the last line on stdout."""
    report = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": stats,
                "split": IMAGES,
                "evaluated_samples": evaluated,
                "available_samples": available,
                "details": details,
            }
        }
    )
    report.save(args.output)

    measured = report.document["datasets"][args.dataset_id]["metrics"]
    rounded = {name: round(value, 4) for name, value in measured.items()}
    print(json.dumps(rounded))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpk = parse_mpks(args.mpk)

    image_decoder = f"Pillow {Image.__version__}, libjpeg {features.version('jpg')}"
    log(f"COCO image decoding with {image_decoder}, NumPy {np.__version__}")

    ground_truth, image_ids, available = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)

    with model_package("detr_resnet_101", {"model": mpk}) as model_package_dir:
        with DetrResnet101(model_package_dir) as model:
            detections, inference_seconds = predict(model, args.dataset_dir / IMAGES, records)

    stats, scoring_seconds = evaluate(ground_truth, detections, image_ids)

    details = {
        "detections": len(detections),
        "inference_seconds": round(inference_seconds, 1),
        "scoring_seconds": round(scoring_seconds, 1),
    }
    save_report(args, stats, len(image_ids), available, details)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
