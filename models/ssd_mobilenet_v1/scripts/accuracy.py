"""Measure SSD-MobileNet V1 COCO bounding-box AP and AR on a Modalix board. See docs/getting-started.md for setup.

Evaluation protocol, after the TensorFlow Object Detection API (https://github.com/tensorflow/models/tree/master/research/object_detection)
and COCO detection evaluation (https://cocodataset.org/#detection-eval):
- Split: COCO 2017 val, one image per sample, drawn by `subset.sample` when `--limit` is set.
- Transforms: decode to RGB ignoring EXIF orientation, as the annotations do. Neat stretches each frame to 300x300
  and scales pixels to [-1, 1].
- Decoding: Neat's Ssd box decoder selects the highest-scoring class per anchor, suppresses overlaps within a class
  above IoU 0.6, and keeps up to 100 detections scoring at least 1e-8, in original image pixels.
- Metrics: COCOeval bbox AP and AR at maxDets 1, 10, and 100 over every sampled image, including images without a
  detection.
- Deviations: TensorFlow ranks every anchor-class pair, so one anchor can carry several labels. Neat keeps one label
  per anchor, which can change AP and AR. TensorFlow's bilinear resize also samples without a half-pixel offset.
- Overlap: TensorFlow held out its own COCO 2014 minival, which shares 996 of these 5,000 images. The checkpoint may
  have been trained on the others, so its AP on unseen images can be lower.
"""

from __future__ import annotations

import contextlib
import io
import time
from pathlib import Path

import numpy as np
from calibration import decode_image
from faster_coco_eval import COCO, COCOeval_faster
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
from utils.accuracy_helpers import coco_rows, coco_stats

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import SsdMobilenetV1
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
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4


def load_dataset(dataset: Path, limit: int | None) -> tuple[COCO, list[int], int]:
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset / ANNOTATIONS))

    available = sorted(ground_truth.getImgIds())
    image_ids = subset.sample(available, limit)

    return ground_truth, image_ids, len(available)


def predict(model: SsdMobilenetV1, image_dir: Path, records: list[dict]) -> tuple[np.ndarray, float]:
    """Return COCO rows in dataset order and end-to-end loop seconds."""

    def load_image(record: dict) -> np.ndarray:
        return read_rgb(image_dir / record["file_name"], record)

    def collect() -> None:
        record, sample = queue.pull()
        boxes = model.detections(sample.tensors)
        rows.append(coco_rows(boxes, record["id"]))
        log_progress(len(rows), len(records), started)

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    rows = []
    started = time.monotonic()
    with RunnerQueue(model.model, options) as queue:
        with contextlib.closing(prefetched(load_image, records)) as images:
            for record, image in zip(records, images, strict=True):
                tensor = model.frame_tensor(image)
                if queue.full:
                    collect()
                queue.push(tensor, record)

        queue.close_input()
        while queue.in_flight:
            collect()

        elapsed = time.monotonic() - started

    if not any(len(row) for row in rows):
        raise SystemExit("the model produced no detections")

    return np.concatenate(rows), elapsed


def read_rgb(path: Path, record: dict) -> np.ndarray:
    """Decode an original image to HWC uint8 RGB, in the size its annotations use."""
    image = decode_image(path.read_bytes())
    height, width = image.shape[:2]
    if (width, height) != (record["width"], record["height"]):
        raise SystemExit(f"{path} is {width}x{height}, but its annotations say {record['width']}x{record['height']}")

    return image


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

    stats = coco_stats(scorer, METRICS, MAX_DETECTIONS)
    scoring_seconds = time.monotonic() - started

    return stats, scoring_seconds


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    mpk = parse_mpk(args.mpk)

    ground_truth, image_ids, available = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)

    with (
        model_package("ssd_mobilenet_v1", {"model": mpk}) as model_package_dir,
        SsdMobilenetV1(model_package_dir) as model,
    ):
        detections, inference_seconds = predict(model, args.dataset_dir / IMAGES, records)

    stats, scoring_seconds = evaluate(ground_truth, detections, image_ids)

    save_accuracy_report(
        args.output,
        args.dataset_id,
        stats,
        split=IMAGES,
        evaluated_samples=len(image_ids),
        available_samples=available,
        details={
            "detections": len(detections),
            "inference_seconds": round(inference_seconds, 1),
            "scoring_seconds": round(scoring_seconds, 1),
        },
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
