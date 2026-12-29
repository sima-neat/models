"""Measure Faster R-CNN's COCO bounding-box AP and AR with both MPKs on a Modalix board.

See docs/getting-started.md for DevKit setup and accuracy commands.

Score COCO 2017 validation images, or a seeded sample with --limit. Every original RGB image takes the path of
FasterRcnnResnet50FpnV2.infer(): Neat's letterbox, both components, and the CPU steps between and after them, with
torchvision's score threshold of 0.05, class NMS at 0.5 and at most 100 detections per image.

See https://github.com/pytorch/vision/tree/main/references/detection and https://cocodataset.org/#detection-eval.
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
from model_report.accuracy import log_progress, parse_accuracy_args, parse_mpks, prefetched, save_accuracy_report
from utils.accuracy_helpers import coco_rows, coco_stats, read_rgb

# Host scoring can load without the DevKit runtime.
try:
    from inference import FasterRcnnResnet50FpnV2
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

COMPONENTS = ("backbone", "box_head")
IMAGES = "val2017"
ANNOTATIONS = "annotations/instances_val2017.json"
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
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset_dir / ANNOTATIONS))

    available = sorted(ground_truth.getImgIds())
    image_ids = subset.sample(available, limit)

    return ground_truth, image_ids, len(available)


def predict(model: FasterRcnnResnet50FpnV2, image_dir: Path, records: list[dict]) -> tuple[np.ndarray, float]:
    """Return the COCO rows of every image's detections, and the seconds they took."""
    rows = []

    def load_image(record: dict) -> np.ndarray:
        return read_rgb(image_dir / record["file_name"], record)

    started = time.monotonic()
    # infer() runs one image at a time, because queuing would need performance.py's three dependent stages here too.
    # 5,000 images fit CI's 45 minutes at up to 0.54 s each.
    with contextlib.closing(prefetched(load_image, records)) as images:
        for record, image in zip(records, images, strict=True):
            rows.append(coco_rows(model.infer(image), record["id"]))
            log_progress(len(rows), len(records), started)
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
    args = parse_accuracy_args(__doc__, argv)
    if args.dataset_id != "coco-2017-val":
        raise SystemExit("--dataset must be coco-2017-val=<extracted directory>")

    mpks = parse_mpks(args.mpk, COMPONENTS)

    ground_truth, image_ids, available = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)
    width = max(record["width"] for record in records)
    height = max(record["height"] for record in records)

    with (
        model_package("faster_rcnn_resnet50_fpn_v2", mpks) as model_package_dir,
        FasterRcnnResnet50FpnV2(model_package_dir, max_frame_width=width, max_frame_height=height) as model,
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
            "preprocessing": (
                f"original RGB -> native top-left letterbox to {FasterRcnnResnet50FpnV2.INPUT_WIDTH}x"
                f"{FasterRcnnResnet50FpnV2.INPUT_HEIGHT}, ImageNet normalization"
            ),
            "postprocessing": (
                f"C kernel on the CPU: {FasterRcnnResnet50FpnV2.REGIONS} proposals and RoIAlign, softmax above 0.05, "
                "class NMS at 0.5, top 100"
            ),
            "inference_seconds": round(inference_seconds, 1),
            "scoring_seconds": round(scoring_seconds, 1),
        },
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
