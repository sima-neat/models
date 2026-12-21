r"""Measure YOLOv8l-seg COCO mask AP and AR and box AP with its MPK on a Modalix board.

Set up the DevKit as in step 8 of docs/getting-started.md, then run from /media/nvme/neat-tests/yolov8l_seg:

    ~/pyneat/bin/python models/yolov8l_seg/scripts/accuracy.py \
        --mpk model=build/yolov8l_seg/w8a8/model/yolov8l_seg_w8a8_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/accuracy

It writes results/accuracy/model-report.json.

Evaluation protocol, after Ultralytics segmentation validation (https://docs.ultralytics.com/tasks/segment/) and
the COCO detection evaluation (https://cocodataset.org/#detection-eval):

- Split: COCO 2017 val, one image per sample, drawn by `subset.sample` when `--limit` is set.
- Transforms: decode to RGB ignoring EXIF orientation, as the annotations do. Neat letterboxes each frame to the
  640x640 input and scales pixels to [0, 1].
- Decoding: Neat's YoloV8Seg box decoder keeps the best class of each cell when it scores at least 0.001, drops
  a same-class box whose IoU with a better one exceeds 0.7, and keeps up to 300 detections. Boxes are whole
  original-image pixels. Each 160x160 mask is resampled bilinearly to the original image, cut to its box,
  thresholded at 0.5 and encoded as COCO RLE.
- Metrics: COCOeval segm AP and AR at maxDets 1, 10 and 100, and bbox AP, both from one result set, over every
  sampled image, including images without a detection.
- Deviations: Ultralytics validates rectangular batches padded to a stride multiple. Here every frame fills the
  square 640x640 input that `infer()` uses. Ultralytics scores every cell-class pair above 0.001, so one cell can
  carry several labels, and resizes mask logits to the input before it crops them. One label per cell, whole-pixel
  boxes and probabilities cropped at 160x160 can change AP and AR.
"""

# Copied from models/yolov8n_seg/scripts/accuracy.py

from __future__ import annotations

import contextlib
import io
import multiprocessing
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from calibration import decode_image
from faster_coco_eval import COCO, COCOeval_faster
from faster_coco_eval.core import mask as mask_util
from inference import Yolov8lSeg
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from utils.accuracy_helpers import (
    RunnerQueue,
    coco_stats,
    log_progress,
    parse_args,
    parse_mpks,
    prefetched,
    run_lengths,
    save_report,
)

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
# Restoring and encoding up to 300 masks per image is Python work, so it runs in processes beside inference.
MASK_WORKERS = 8
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4


def load_dataset(dataset: Path, limit: int | None) -> tuple[COCO, list[int], int, np.ndarray]:
    """Return the ground truth, the sampled image IDs, the number they are drawn from and the category IDs by class."""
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


def predict(
    model: Yolov8lSeg, image_dir: Path, records: list[dict], categories: np.ndarray
) -> tuple[list[dict], float]:
    """Return every detection as a COCO result, in dataset order, and the seconds the loop took.

    The timed loop includes image loading, runner startup, inference, decoding, mask restoration and the worker
    processes' startup and shutdown.
    """

    def load_image(record: dict) -> np.ndarray:
        image = decode_image((image_dir / record["file_name"]).read_bytes())

        # The model maps detections onto the decoded image, and COCO scores them against the annotated size.
        annotated = (record["height"], record["width"])
        if image.shape[:2] != annotated:
            raise ValueError(f"{record['file_name']} decodes to {image.shape[:2]}, annotated as {annotated}")

        return image

    def collect() -> None:
        """Decode the oldest queued result and send its masks to a worker process."""
        record, sample = queue.pull()
        boxes, input_masks = model.detections(sample.tensors, record["width"], record["height"])
        restoring.append(workers.submit(coco_results, boxes, input_masks, record, categories))
        if len(restoring) > 2 * MASK_WORKERS:
            image_results.append(restoring.popleft().result())

        log_progress(len(image_results) + len(restoring), len(records), started)

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    image_results = []
    restoring = deque()
    started = time.monotonic()
    with RunnerQueue(model.model, options) as queue:
        spawn = multiprocessing.get_context("spawn")
        images = prefetched(load_image, records)
        with ProcessPoolExecutor(MASK_WORKERS, mp_context=spawn) as workers, contextlib.closing(images):
            for record, image in zip(records, images, strict=True):
                tensor = model.frame_tensor(image)
                if queue.full:
                    collect()
                queue.push(tensor, record)

            queue.close_input()
            while queue.in_flight:
                collect()

            while restoring:
                image_results.append(restoring.popleft().result())

        elapsed = time.monotonic() - started

    detections = [result for results in image_results for result in results]
    if not detections:
        raise SystemExit("the model produced no detections")

    return detections, elapsed


def coco_results(boxes: np.ndarray, input_masks: np.ndarray, record: dict, categories: np.ndarray) -> list[dict]:
    """Restore one image's masks with the model's own step and return its COCO results, each with an RLE mask."""
    width, height = record["width"], record["height"]
    masks = Yolov8lSeg.restore_masks(boxes, input_masks, width, height)

    corners = boxes[:, :4].astype(int).tolist()
    rles = [
        {"size": [height, width], "counts": run_lengths(mask, y1, x1, height, width)}
        for mask, (x1, y1, _, _) in zip(masks, corners, strict=True)
    ]
    encoded = mask_util.frPyObjects(rles, height, width) if rles else []

    return [
        {
            "image_id": record["id"],
            "category_id": int(categories[int(class_id)]),
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "score": float(score),
            "segmentation": rle,
        }
        for (x1, y1, x2, y2), (score, class_id), rle in zip(corners, boxes[:, 4:], encoded, strict=True)
    ]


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
        stats.update(coco_stats(scorer, metrics, MAX_DETECTIONS))

    scoring_seconds = time.monotonic() - started

    return stats, scoring_seconds


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv, __doc__)
    mpk = parse_mpks(args.mpk)

    ground_truth, image_ids, available, categories = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)

    with model_package("yolov8l_seg", {"model": mpk}) as model_package_dir, Yolov8lSeg(model_package_dir) as model:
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
