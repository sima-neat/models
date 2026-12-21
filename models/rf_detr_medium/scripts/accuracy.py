r"""Measure RF-DETR Medium COCO bounding-box AP and AR with both MPKs on a Modalix board.

Set up the DevKit as in step 8 of docs/getting-started.md, then run from /media/nvme/neat-tests/rf_detr_medium:

    ~/pyneat/bin/python models/rf_detr_medium/scripts/accuracy.py \
        --mpk backbone=build/rf_detr_medium/w8a16_w16a16/backbone/rf_detr_medium_w8a16_w16a16_backbone_mpk.tar.gz \
        --mpk decoder=build/rf_detr_medium/w8a16_w16a16/decoder/rf_detr_medium_w8a16_w16a16_decoder_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/accuracy

It writes results/accuracy/model-report.json.

Evaluation protocol, after RF-DETR's COCO evaluation (https://github.com/roboflow/rf-detr) and the COCO detection
evaluation (https://cocodataset.org/#detection-eval):

- Split: COCO 2017 val, one image per sample, drawn by `subset.sample` when `--limit` is set.
- Transforms: decode to RGB with OpenCV ignoring EXIF orientation, as the annotations do. Neat stretches each
  frame to the 576x576 input with ImageNet normalization.
- Decoding: the class's `infer()` path. The CPU passes the backbone's 300 best proposals to the decoder,
  Neat's DetrFocal box decoder keeps the 300 best sigmoid box-class pairs on a 65,536x65,536 canvas, and the CPU
  rescales them to original pixels.
- Metrics: COCOeval bbox AP and AR at maxDets 1, 10 and 100, over every sampled image, including images without
  a detection.
- Deviation: of those 300 pairs, the class drops pairs scoring below 0.001 and the logit slots that are not COCO
  categories, which COCOeval would not score.
"""

# Copied from models/rf_detr_nano/scripts/accuracy.py

from __future__ import annotations

import contextlib
import io
import time
from pathlib import Path

import cv2
import numpy as np
from faster_coco_eval import COCO, COCOeval_faster
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from utils.accuracy_helpers import (
    RunnerQueue,
    coco_rows,
    coco_stats,
    log_progress,
    parse_args,
    parse_mpks,
    prefetched,
    read_rgb,
    save_report,
)

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import RfDetrMedium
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
# Frames each runner keeps in flight, as in performance.py.
QUEUE_DEPTH = 4
# RfDetrMedium.infer()'s default per-component timeout.
PULL_TIMEOUT_MS = 120_000


def load_dataset(dataset_dir: Path, limit: int | None) -> tuple[COCO, list[int], int]:
    """Return the ground truth, the sampled image IDs, and the available count."""
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset_dir / ANNOTATIONS))

    available = sorted(ground_truth.getImgIds())
    image_ids = subset.sample(available, limit)

    return ground_truth, image_ids, len(available)


def predict(model: RfDetrMedium, image_dir: Path, records: list[dict]) -> tuple[np.ndarray, float]:
    """Queue frames through the class's backbone and decoder, collect rows in dataset order and time the loop.

    Each step of infer() runs on the class's configured models, but on local queued runners, so the backbone works
    on the next frames while the decoder works on the current one. The timed loop includes image loading, runner
    builds, inference and decoding.
    """
    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    rows = []

    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        return read_rgb(path, record)

    def start_decoder() -> None:
        """Pass the oldest backbone result to the decoder, making room in its queue first."""
        record, sample = backbone.pull()
        inputs = model.decoder_inputs(sample.tensors)
        if decoder.full:
            collect_boxes()
        decoder.push(inputs, record)

    def collect_boxes() -> None:
        """Decode the oldest decoder result into COCO rows."""
        record, sample = decoder.pull()
        boxes = model.detections(sample.tensors, record["width"], record["height"])
        rows.append(coco_rows(boxes, record["id"]))
        log_progress(len(rows), len(records), started)

    started = time.monotonic()
    with (
        RunnerQueue("backbone", model.backbone, options, PULL_TIMEOUT_MS) as backbone,
        RunnerQueue("decoder", model.decoder, options, PULL_TIMEOUT_MS) as decoder,
    ):
        with contextlib.closing(prefetched(load_image, records)) as images:
            for record, image in zip(records, images, strict=True):
                inputs = [model.frame_tensor(image)]
                if backbone.full:
                    start_decoder()
                backbone.push(inputs, record)

        backbone.close_input()
        while backbone.in_flight:
            start_decoder()

        decoder.close_input()
        while decoder.in_flight:
            collect_boxes()

        elapsed = time.monotonic() - started

    if not any(len(row) for row in rows):
        raise SystemExit("the model produced no detections")

    detections = np.concatenate(rows)

    return detections, elapsed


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
    args = parse_args(argv, __doc__)
    mpks = parse_mpks(args.mpk)

    log(f"COCO image decoding with OpenCV {cv2.__version__}, NumPy {np.__version__}")

    ground_truth, image_ids, available = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)

    with model_package("rf_detr_medium", mpks) as model_package_dir, RfDetrMedium(model_package_dir) as model:
        detections, inference_seconds = predict(model, args.dataset_dir / IMAGES, records)

    stats, scoring_seconds = evaluate(ground_truth, detections, image_ids)

    details = {
        "detections": len(detections),
        "inference_seconds": round(inference_seconds, 1),
        "scoring_seconds": round(scoring_seconds, 1),
    }
    save_report(args, IMAGES, stats, len(image_ids), available, details)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
