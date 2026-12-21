r"""Measure YOLOv8n COCO bounding-box AP and AR with its MPK on a Modalix board.

Set up the DevKit as in step 8 of docs/getting-started.md, then run from /media/nvme/neat-tests/yolov8n:

    ~/pyneat/bin/python models/yolov8n/scripts/accuracy.py \
        --mpk model=build/yolov8n/w8a8/model/yolov8n_w8a8_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/accuracy

It writes results/accuracy/model-report.json.

Evaluation protocol, after Ultralytics validation (https://docs.ultralytics.com/modes/val/) and the
COCO detection evaluation (https://cocodataset.org/#detection-eval):

- Split: COCO 2017 val, one image per sample, drawn by `subset.sample` when `--limit` is set.
- Transforms: decode to RGB ignoring EXIF orientation, as the annotations do. Neat letterboxes each
  frame to the 640x640 input with gray (114) padding and scales pixels to [0, 1].
- Decoding: Neat's YoloV8 box decoder, the one `infer()` uses. It keeps the best class of each cell
  when it scores at least 0.001, drops a same-class box whose IoU with a better one exceeds 0.7,
  and keeps up to 300 boxes, in whole pixels of the original image.
- Metrics: COCOeval bbox AP and AR at maxDets 1, 10 and 100, over every sampled image, including
  images without a detection.
- Deviations: Ultralytics validates rectangular batches padded to a stride multiple. Here every
  frame fills the square 640x640 input that `infer()` uses. Ultralytics also scores every
  cell-class pair above 0.001, so one cell can give boxes of several classes, while the native
  decoder keeps one class per cell. It also returns whole-pixel corners, where Ultralytics keeps
  fractional ones.
"""

# Copied from models/yolo26n/scripts/accuracy.py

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
from utils.accuracy_helpers import (
    RunnerQueue,
    coco_rows,
    coco_stats,
    log_progress,
    parse_args,
    parse_mpks,
    prefetched,
    save_report,
)

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import Yolov8n
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

ANNOTATIONS = "annotations/instances_val2017.json"
IMAGES = "val2017"
COCO_CLASS_COUNT = 80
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
# Frames in flight on the runner: the depth YOLO26n measured on the same COCO loop, not yet measured here.
QUEUE_DEPTH = 4


def load_dataset(dataset: Path, limit: int | None) -> tuple[COCO, list[int], int, np.ndarray]:
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset / ANNOTATIONS))

    available = sorted(ground_truth.getImgIds())
    image_ids = subset.sample(available, limit)

    # Ultralytics numbers the 80 COCO classes in category-id order.
    categories = np.array(sorted(ground_truth.getCatIds()))
    if len(categories) != COCO_CLASS_COUNT:
        raise SystemExit(f"expected {COCO_CLASS_COUNT} COCO categories, found {len(categories)}")

    return ground_truth, image_ids, len(available), categories


def predict(model: Yolov8n, image_dir: Path, records: list[dict], categories: np.ndarray) -> tuple[np.ndarray, float]:
    """Return COCO rows in dataset order and the seconds the loop took.

    The timed loop includes image loading, runner startup, inference and decoding.
    """

    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        return decode_image(path.read_bytes())

    def collect() -> None:
        """Decode the oldest queued result into COCO rows."""
        record, sample = queue.pull()
        boxes = model.detections(sample.tensors)
        rows.append(coco_rows(boxes, record["id"], categories))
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
    mpk = parse_mpks(args.mpk)

    ground_truth, image_ids, available, categories = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)

    with model_package("yolov8n", {"model": mpk}) as model_package_dir, Yolov8n(model_package_dir) as model:
        detections, inference_seconds = predict(model, args.dataset_dir / IMAGES, records, categories)

    stats, scoring_seconds = evaluate(ground_truth, detections, image_ids)

    save_report(
        args,
        stats,
        split=IMAGES,
        evaluated_samples=len(image_ids),
        available_samples=available,
        detections=len(detections),
        inference_seconds=inference_seconds,
        scoring_seconds=scoring_seconds,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
