"""Measure EfficientSAM3 RepViT-M COCO box and mask AP and AR with both MPKs on a Modalix board.

See docs/getting-started.md for DevKit setup and accuracy commands.

Protocol, this package's own, because SAM 3 and EfficientSAM3 publish no text-prompted COCO AP:

- Split: a seeded sample of the 5000 images of instances_val2017.json. model.yaml sets its size.
- Prompts: the 80 COCO names in category-ID order, encoded once. Every image runs once per name.
- Transform: Efficientsam3RepvitM.prepare_image, a 1008x1008 stretch scaled to -1 to 1, on images read without their
  EXIF orientation, as the annotations are drawn.
- Decoding: the 100 best scores among an image's 80 x 200 name and query pairs, the most COCO scores per image. The
  first name wins a tie. Efficientsam3RepvitM.restore maps their boxes and masks to source pixels, as infer() does.
- Metrics: faster-coco-eval bbox and segm AP and AR at maxDets 1, 10 and 100 over every sampled image. Each IoU type
  gets results without the other's field, so COCO takes a mask's area from the mask rather than its box.
"""

from __future__ import annotations

import contextlib
import io
import time
from pathlib import Path

import cv2
import numpy as np
from faster_coco_eval import COCO, COCOeval_faster
from inference import Efficientsam3RepvitM
from model_inputs import subset
from model_inputs.package import model_package, runtime_directory
from model_report import log
from model_report.accuracy import (
    RunnerQueue,
    log_progress,
    parse_accuracy_args,
    parse_mpks,
    prefetched,
    save_accuracy_report,
)
from utils.accuracy_helpers import BestQueries, coco_detections, coco_results, coco_stats, read_rgb

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

COMPONENTS = ("text_encoder", "image_model")
ANNOTATIONS = "annotations/instances_val2017.json"
IMAGES = "val2017"
COCO_CLASS_COUNT = 80
# Metric name suffix in model.yaml -> COCOeval_faster.stats_as_dict label. With maxDets [1, 10, 100], AR_all,
# AR_second and AR_third are the recall at 1, 10 and 100 detections per image.
LABELS = {
    "map": "AP_all",
    "ap50": "AP_50",
    "ap75": "AP_75",
    "ap_small": "AP_small",
    "ap_medium": "AP_medium",
    "ap_large": "AP_large",
    "ar1": "AR_all",
    "ar10": "AR_second",
    "ar100": "AR_third",
    "ar_small": "AR_small",
    "ar_medium": "AR_medium",
    "ar_large": "AR_large",
}
METRICS = {
    "bbox": {f"coco_{name}": label for name, label in LABELS.items()},
    "segm": {f"coco_mask_{name}": label for name, label in LABELS.items()},
}
MAX_DETECTIONS = [1, 10, 100]
# Prompts queued on the image model at once, so the next input transfers while the MLA runs the current one.
QUEUE_DEPTH = 4


def load_dataset(dataset: Path, limit: int | None) -> tuple[COCO, list[int], int, list[str], list[int]]:
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset / ANNOTATIONS))

    available = sorted(ground_truth.getImgIds())
    image_ids = subset.sample(available, limit)

    records = sorted(ground_truth.dataset["categories"], key=lambda row: row["id"])
    if len(records) != COCO_CLASS_COUNT:
        raise SystemExit(f"expected {COCO_CLASS_COUNT} COCO categories, found {len(records)}")

    names = [row["name"] for row in records]
    categories = [row["id"] for row in records]

    return ground_truth, image_ids, len(available), names, categories


def predict(
    model: Efficientsam3RepvitM, names: list[str], categories: list[int], image_dir: Path, records: list[dict]
) -> tuple[list[dict], float]:
    """Return COCO results in dataset order and the seconds the image loop took. Prompt encoding is not timed."""
    embeddings = [model.encode_prompt(name) for name in names]

    def load_image(record: dict) -> np.ndarray:
        return read_rgb(image_dir / record["file_name"], record)

    def collect() -> None:
        nonlocal best, count
        (record, category), sample = queue.pull()
        best.add(category, *model.read_outputs(sample.tensors))
        if category != categories[-1]:
            return

        instances = model.restore(*best.selected(), record["width"], record["height"])
        detections.extend(coco_detections(instances, best.categories, record["id"]))
        best = BestQueries(MAX_DETECTIONS[-1])
        count += 1
        log_progress(count, len(records), started, every=10)

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    detections: list[dict] = []
    best = BestQueries(MAX_DETECTIONS[-1])
    count = 0
    started = time.monotonic()
    with RunnerQueue(model.image_model, options, timeout_ms=model.INFERENCE_TIMEOUT_MS) as queue:
        with contextlib.closing(prefetched(load_image, records)) as images:
            for record, image in zip(records, images, strict=True):
                # Only the prompt changes between an image's runs, so they share its pixels.
                pixels = model.pixel_tensor(image)
                for category, embedding in zip(categories, embeddings, strict=True):
                    if queue.full:
                        collect()
                    queue.push([pixels, model.prompt_tensor(embedding)], (record, category))

        queue.close_input()
        while queue.in_flight:
            collect()

        elapsed = time.monotonic() - started

    return detections, elapsed


def evaluate(ground_truth: COCO, detections: list[dict], image_ids: list[int]) -> tuple[dict[str, float], float]:
    """Score COCO box and mask results on all sampled images, including those with no detection."""
    started = time.monotonic()
    stats: dict[str, float] = {}

    for iou_type, metrics in METRICS.items():
        with contextlib.redirect_stdout(io.StringIO()):
            results = ground_truth.loadRes(coco_results(detections, iou_type))

        scorer = COCOeval_faster(ground_truth, results, iou_type, print_function=log)
        scorer.params.imgIds = image_ids
        scorer.evaluate()
        scorer.accumulate()
        scorer.summarize()
        stats.update(coco_stats(scorer, metrics, MAX_DETECTIONS))

    return stats, time.monotonic() - started


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    mpks = parse_mpks(args.mpk, COMPONENTS)

    log(f"OpenCV {cv2.__version__}, NumPy {np.__version__}")
    ground_truth, image_ids, available, names, categories = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)
    tokenizer = runtime_directory(
        mpks["text_encoder"], args.resources, component="text_encoder", folder="tokenizer", marker="tokenizer.json"
    )

    with (
        model_package("efficientsam3_repvit_m", mpks, {"tokenizer": tokenizer}) as model_package_dir,
        Efficientsam3RepvitM(model_package_dir) as model,
    ):
        detections, inference_seconds = predict(model, names, categories, args.dataset_dir / IMAGES, records)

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
            "prompts_per_image": len(names),
            "inference_seconds": round(inference_seconds, 1),
            "scoring_seconds": round(scoring_seconds, 1),
        },
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
