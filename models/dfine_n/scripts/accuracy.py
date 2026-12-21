r"""Measure D-FINE Nano COCO bounding-box AP and AR with both MPKs on a Modalix board.

Set up the DevKit as in step 8 of docs/getting-started.md, then run from /media/nvme/neat-tests/dfine_n:

    ~/pyneat/bin/python models/dfine_n/scripts/accuracy.py \
        --mpk backbone=build/dfine_n/w8a8_mixed_w16a16/backbone/dfine_n_w8a8_mixed_w16a16_backbone_mpk.tar.gz \
        --mpk decoder=build/dfine_n/w8a8_mixed_w16a16/decoder/dfine_n_w8a8_mixed_w16a16_decoder_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/accuracy

It writes results/accuracy/model-report.json.

Score COCO 2017 validation images, or a seeded sample with --limit. Neat stretches the original RGB pixels to
640×640 and scales them to [0, 1]. The CPU selects 300 proposals, and Neat's DetrFocal box decoder keeps the
300 highest-scoring query-class pairs without NMS. COCO counts images with no detections and reports box AP and
recall at 1, 10 and 100 detections.

See https://github.com/Peterande/D-FINE and https://cocodataset.org/#detection-eval.
"""

from __future__ import annotations

import contextlib
import io
import time
from pathlib import Path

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
    from inference import DfineN
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

IMAGES = "val2017"
ANNOTATIONS = "annotations/instances_val2017.json"
# Frames each runner keeps in flight, as in performance.py.
QUEUE_DEPTH = 4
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


def load_dataset(dataset_dir: Path, limit: int | None) -> tuple[COCO, list[int], int]:
    """Return the ground truth, the sampled image IDs, and the available count."""
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset_dir / ANNOTATIONS))

    available = sorted(ground_truth.getImgIds())
    image_ids = subset.sample(available, limit)

    return ground_truth, image_ids, len(available)


def load_inputs(ground_truth: COCO, image_ids: list[int]) -> tuple[list[dict], int, int]:
    """Check the COCO labels and size the backbone for the sampled images."""
    records = ground_truth.loadImgs(image_ids)

    categories = sorted(ground_truth.getCatIds())
    if categories != list(DfineN.CATEGORY_IDS):
        raise SystemExit(f"expected the 80 COCO categories {DfineN.CATEGORY_IDS}, got {categories}")

    width = max(record["width"] for record in records)
    height = max(record["height"] for record in records)

    return records, width, height


def predict(model: DfineN, image_dir: Path, records: list[dict]) -> tuple[np.ndarray, float]:
    """Overlap backbone and decoder work while keeping predictions in COCO image order."""
    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH
    options.output_memory = pyneat.OutputMemory.ZeroCopy

    rows = []

    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        return read_rgb(path, record)

    def start_decoder() -> None:
        """Pass the oldest backbone result to the decoder."""
        record, sample = backbone.pull()
        decoder.push(model.decoder_inputs(sample.tensors), record)
        # Each decoder input retains a backbone buffer. Free one before the next backbone push or pull.
        if decoder.full:
            collect_boxes()

    def collect_boxes() -> None:
        """Decode the oldest decoder result into COCO rows."""
        record, sample = decoder.pull()
        boxes = model.detections(sample.tensors, record["width"], record["height"])
        rows.append(coco_rows(boxes, record["id"]))
        log_progress(len(rows), len(records), started)

    started = time.monotonic()
    with (
        RunnerQueue("backbone", model.backbone, options) as backbone,
        RunnerQueue("decoder", model.decoder, options) as decoder,
    ):
        with contextlib.closing(prefetched(load_image, records)) as images:
            for record, image in zip(records, images, strict=True):
                if backbone.full:
                    start_decoder()
                backbone.push([model.frame_tensor(image)], record)

        backbone.close_input()
        while backbone.in_flight:
            start_decoder()

        decoder.close_input()
        while decoder.in_flight:
            collect_boxes()

        elapsed = time.monotonic() - started

    if not any(len(row) for row in rows):
        raise SystemExit("the model produced no detections")

    return np.concatenate(rows), elapsed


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

    ground_truth, image_ids, available = load_dataset(args.dataset_dir, args.limit)
    records, width, height = load_inputs(ground_truth, image_ids)

    with (
        model_package("dfine_n", mpks) as model_package_dir,
        DfineN(model_package_dir, max_frame_width=width, max_frame_height=height) as model,
    ):
        detections, inference_seconds = predict(model, args.dataset_dir / IMAGES, records)

    stats, scoring_seconds = evaluate(ground_truth, detections, image_ids)

    save_report(args, IMAGES, stats, len(image_ids), available, len(detections), inference_seconds, scoring_seconds)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
