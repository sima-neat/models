r"""Measure YOLOv8n-seg COCO mask AP and AR and box AP with its MPK on a Modalix board.

Set up the DevKit as in step 8 of docs/getting-started.md, then run from /media/nvme/neat-tests/yolov8n_seg:

    ~/pyneat/bin/python models/yolov8n_seg/scripts/accuracy.py \
        --mpk model=build/yolov8n_seg/w8a8/model/yolov8n_seg_w8a8_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/accuracy

It writes results/accuracy/model-report.json.

Evaluation protocol, after Ultralytics segmentation validation (https://docs.ultralytics.com/tasks/segment/) and
the COCO detection evaluation (https://cocodataset.org/#detection-eval):

- Split: COCO 2017 val, one image per sample, drawn by `subset.sample` when `--limit` is set.
- Transforms: decode to RGB ignoring EXIF orientation, as the annotations do. inference.py letterboxes each image
  to the 640x640 input with fill 114 and scales pixels to [0, 1].
- Decoding: the w8a8 build's int8 heads are dequantized with each output's scale and zero point. inference.py
  keeps every class score above 0.001, the best 30,000 of them, then class-aware NMS at IoU 0.7 keeping at most
  300 detections, Ultralytics' validation settings. Masks are cropped and resized to the original image as
  Ultralytics' process_mask_native and scale_masks do. This script encodes them as COCO RLE.
- Metrics: COCOeval segm AP and AR at maxDets 1, 10 and 100, and bbox AP, both from one result set, over every
  sampled image, including images without a detection.
- Deviation: Ultralytics validates rectangular batches padded to a stride multiple. Here every image fills the
  square 640x640 input that `infer()` uses.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import model_report
import numpy as np
from calibration import decode_image
from faster_coco_eval import COCO, COCOeval_faster
from faster_coco_eval.core import mask as mask_util
from inference import Yolov8nSeg
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log

# Host scoring and the FP32 baseline load without the DevKit runtime.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

ANNOTATIONS = "annotations/instances_val2017.json"
IMAGES = "val2017"
# The published metrics are over the full val2017 split.
VAL2017_IMAGES = 5000
COCO_CLASS_COUNT = 80
# Metric name in model.yaml -> COCOeval_faster.stats_as_dict label, per COCO IoU type. With maxDets [1, 10, 100],
# AR_all, AR_second and AR_third are the recall at 1, 10 and 100 detections per image.
METRICS = {
    "segm": {
        "coco_mask_map": "AP_all",
        "coco_mask_ap50": "AP_50",
        "coco_mask_ap75": "AP_75",
        "coco_mask_ap_small": "AP_small",
        "coco_mask_ap_medium": "AP_medium",
        "coco_mask_ap_large": "AP_large",
        "coco_mask_ar1": "AR_all",
        "coco_mask_ar10": "AR_second",
        "coco_mask_ar100": "AR_third",
        "coco_mask_ar_small": "AR_small",
        "coco_mask_ar_medium": "AR_medium",
        "coco_mask_ar_large": "AR_large",
    },
    "bbox": {"coco_box_map": "AP_all", "coco_box_ap50": "AP_50"},
}
MAX_DETECTIONS = [1, 10, 100]
# Images decode and letterbox on worker threads while the MPK runs. OpenCV releases the GIL while it works.
WORKERS = 4
PREFETCH = 8
# NMS and mask decoding are per-detection Python work. 8 processes keep up with inference on the board's 16 cores.
DECODERS = 8
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4
PULL_TIMEOUT_MS = 120_000


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str]) -> Path:
    if len(values) != 1 or not values[0].startswith("model=") or values[0] == "model=":
        raise SystemExit("--mpk must name exactly model=<path>")

    return Path(values[0].removeprefix("model="))


def load_dataset(dataset: Path, limit: int | None) -> tuple[COCO, list[int], int, np.ndarray]:
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset / ANNOTATIONS))

    available = sorted(ground_truth.getImgIds())
    if len(available) != VAL2017_IMAGES:
        raise SystemExit(f"expected {VAL2017_IMAGES} val2017 images, found {len(available)}")

    image_ids = subset.sample(available, limit)

    # Ultralytics numbers the 80 COCO classes in category-id order.
    categories = np.array(sorted(ground_truth.getCatIds()))
    if len(categories) != COCO_CLASS_COUNT:
        raise SystemExit(f"expected {COCO_CLASS_COUNT} COCO categories, found {len(categories)}")

    return ground_truth, image_ids, len(available), categories


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))

        while pending:
            yield pending.popleft().result()


def run_lengths(region: np.ndarray, top: int, left: int, height: int, width: int) -> list[int]:
    """Uncompressed COCO RLE counts (column-major, background first) of an image that is zero outside region."""
    padded = np.zeros(region.shape[1] * height + 2, dtype=bool)
    padded[1:-1].reshape(region.shape[1], height)[:, top : top + region.shape[0]] = region.T
    changes = np.flatnonzero(padded[1:] != padded[:-1]) + left * height
    # A run that reaches the last pixel already ends at width * height.
    if not changes.size or changes[-1] < width * height:
        changes = np.append(changes, width * height)
    return np.diff(changes, prepend=0).tolist()


def coco_results_from_heads(
    heads: list[tuple[np.ndarray, tuple[float, int] | None]], record: dict, categories: np.ndarray
) -> list[dict]:
    """Dequantize one image's copied heads, as Yolov8nSeg.head_output() read them, and return coco_results().

    Runs in a decoder process, so the w8a8 build's int8 heads cross to it at a quarter of their float32 size and
    are dequantized off the inference loop.
    """
    outputs = [Yolov8nSeg.dequantize(values, quantization) for values, quantization in heads]
    return coco_results(outputs, record, categories)


def coco_results(outputs: list[np.ndarray], record: dict, categories: np.ndarray) -> list[dict]:
    """Decode one image's float32 head outputs with the model's decoder and return its COCO results, each with an
    RLE mask."""
    width, height = record["width"], record["height"]
    segmentations = Yolov8nSeg.decode(outputs, width, height)

    rles = [
        {"size": [height, width], "counts": run_lengths(mask.pixels, mask.top, mask.left, height, width)}
        for mask in segmentations.masks
    ]
    masks = mask_util.frPyObjects(rles, height, width) if rles else []

    return [
        {
            "image_id": record["id"],
            "category_id": int(categories[class_id]),
            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
            "score": float(score),
            "segmentation": mask,
        }
        for (x1, y1, x2, y2), score, class_id, mask in zip(
            segmentations.boxes, segmentations.scores, segmentations.class_ids, masks, strict=True
        )
    ]


def predict(
    model: Yolov8nSeg, image_dir: Path, records: list[dict], categories: np.ndarray
) -> tuple[list[dict], float]:
    """Queue images on the model's configured runner, decode them in worker processes and time the loop.

    The runner returns results in push order, so each result belongs to the oldest image in flight. Decoded results
    are collected in the same order. The timed loop includes image loading, runner startup, inference, decoding and
    the decoder processes' startup and shutdown.
    """

    def load_image(record: dict) -> np.ndarray:
        image = decode_image((image_dir / record["file_name"]).read_bytes())

        # The model maps detections onto the decoded image, and COCO scores them against the annotated size.
        annotated = (record["height"], record["width"])
        if image.shape[:2] != annotated:
            raise ValueError(f"{record['file_name']} decodes to {image.shape[:2]}, annotated as {annotated}")

        return model.prepare_image(image)

    def collect() -> None:
        # Keep the input tensor until its result arrives: the runner may still read it.
        record, _ = in_flight.popleft()
        sample = runner.pull(PULL_TIMEOUT_MS)
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no result for image {record['id']} within {PULL_TIMEOUT_MS} ms")

        # Copies, because the runner reuses its output buffers while a decoder process may still read them.
        heads = [Yolov8nSeg.head_output(output, copy=True) for output in sample.tensors]
        decoding.append(decoders.submit(coco_results_from_heads, heads, record, categories))
        if len(decoding) > 2 * DECODERS:
            image_results.append(decoding.popleft().result())

        count = len(image_results) + len(decoding)
        if count == 1 or count % 250 == 0 or count == total:
            ms_per_image = (time.monotonic() - started) * 1000 / count
            log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    image_results: list[list[dict]] = []
    in_flight = deque()
    decoding = deque()
    total = len(records)
    runner = None

    started = time.monotonic()
    try:
        spawn = multiprocessing.get_context("spawn")
        images = prefetched(load_image, records)
        with ProcessPoolExecutor(DECODERS, mp_context=spawn) as decoders, contextlib.closing(images):
            for record, image in zip(records, images, strict=True):
                tensor = pyneat.Tensor.from_numpy(image, copy=True)
                if runner is None:
                    runner = model.model.build([tensor], run_options=options)

                if len(in_flight) == QUEUE_DEPTH:
                    collect()

                if not runner.push([tensor]):
                    raise RuntimeError(f"the runner rejected image {record['id']}")
                in_flight.append((record, tensor))

            if runner is not None:
                runner.close_input()
                while in_flight:
                    collect()

            while decoding:
                image_results.append(decoding.popleft().result())

        elapsed = time.monotonic() - started
    finally:
        if runner is not None:
            runner.close()

    detections = [result for results in image_results for result in results]
    if not detections:
        raise SystemExit("the model produced no detections")

    return detections, elapsed


def coco_stats(scorer: COCOeval_faster, metrics: dict[str, str]) -> dict[str, float]:
    """Return every declared metric by its COCOeval label; COCOeval reports -1 for an empty object-size range."""
    if list(scorer.params.maxDets) != MAX_DETECTIONS:
        raise ValueError(f"expected COCOeval maxDets {MAX_DETECTIONS}, got {scorer.params.maxDets}")

    labelled = scorer.stats_as_dict
    stats = {name: float(labelled[label]) for name, label in metrics.items()}

    empty = [name for name, value in stats.items() if value < 0]
    if empty:
        raise SystemExit(f"no ground-truth objects to score for: {', '.join(empty)}")

    return stats


def evaluate(ground_truth: COCO, detections: list[dict], image_ids: list[int]) -> tuple[dict[str, float], float]:
    """Score masks and boxes from one result set on the sampled images, as Ultralytics does."""
    started = time.monotonic()
    with contextlib.redirect_stdout(io.StringIO()):
        results = ground_truth.loadRes(detections)

    stats = {}
    for iou_type, metrics in METRICS.items():
        scorer = COCOeval_faster(ground_truth, results, iou_type, print_function=log)
        scorer.params.imgIds = image_ids
        scorer.evaluate()
        scorer.accumulate()
        scorer.summarize()
        stats.update(coco_stats(scorer, metrics))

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

    ground_truth, image_ids, available, categories = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)

    with model_package("yolov8n_seg", {"model": mpk}) as model_package_dir, Yolov8nSeg(model_package_dir) as model:
        detections, inference_seconds = predict(model, args.dataset_dir / IMAGES, records, categories)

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
