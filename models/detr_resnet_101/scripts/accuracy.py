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
from PIL import Image, features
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
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4


def load_dataset(dataset_dir: Path, limit: int | None) -> tuple[COCO, list[int], int]:
    """Return the ground truth, the sampled image IDs, and the available count."""
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset_dir / ANNOTATIONS))

    available = sorted(ground_truth.getImgIds())
    image_ids = subset.sample(available, limit)

    return ground_truth, image_ids, len(available)


def predict(model: DetrResnet101, image_dir: Path, records: list[dict]) -> tuple[np.ndarray, float]:
    """Return COCO rows in dataset order and the seconds the loop took.

    The timed loop includes image loading, the runner build, inference and decoding.
    """

    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        return read_rgb(path, record)

    def collect() -> None:
        """Decode the oldest queued result into COCO rows."""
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

    image_decoder = f"Pillow {Image.__version__}, libjpeg {features.version('jpg')}"
    log(f"COCO image decoding with {image_decoder}, NumPy {np.__version__}")

    ground_truth, image_ids, available = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)

    with (
        model_package("detr_resnet_101", {"model": mpk}) as model_package_dir,
        DetrResnet101(model_package_dir) as model,
    ):
        detections, inference_seconds = predict(model, args.dataset_dir / IMAGES, records)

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
