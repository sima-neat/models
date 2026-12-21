r"""Measure YOLO26l-pose COCO keypoint and person-box AP and AR with its MPK on a Modalix board.

Set up the DevKit as in step 8 of docs/getting-started.md, then run from /media/nvme/neat-tests/yolo26l_pose:

    ~/pyneat/bin/python models/yolo26l_pose/scripts/accuracy.py \
        --mpk model=build/yolo26l_pose/w8a8/model/yolo26l_pose_w8a8_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/accuracy

It writes results/accuracy/model-report.json.

Evaluation protocol, after Ultralytics pose validation (https://docs.ultralytics.com/tasks/pose/) and the COCO
keypoint evaluation (https://cocodataset.org/#keypoints-eval):

- Split: COCO 2017 val images with at least one person whose keypoints are labelled, one image per sample, drawn by
  `subset.sample` when `--limit` is set.
- Transforms: decode to RGB ignoring EXIF orientation, as the annotations do. Neat letterboxes each frame to the
  640x640 input with fill 114 and scales pixels to [0, 1].
- Decoding: Neat's YoloV26Pose decoder keeps up to 300 people scoring at least 0.001, Ultralytics' validation
  limits, with no NMS. Boxes and keypoints are whole original-image pixels, clipped to the image.
- Metrics: COCOeval keypoint AP and AR by OKS with 20 people per image, and person-box AP, over every sampled image,
  including images without a detection.
- Deviations: Ultralytics validates rectangular batches padded to a stride multiple and scores fractional
  coordinates. Here every frame fills the square 640x640 input that `infer()` uses, and coordinates are rounded.
"""

# Copied from models/yolo26n_pose/scripts/accuracy.py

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
from calibration import decode_image
from faster_coco_eval import COCO, COCOeval_faster
from inference import PosePredictions, Yolo26lPose
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log

# Host scoring and the FP32 baseline load without the DevKit runtime.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

ANNOTATIONS = "annotations/person_keypoints_val2017.json"
IMAGES = "val2017"
# Ultralytics' COCO-pose validation set: the val2017 images with at least one person whose keypoints are labelled.
SCORED_IMAGES = 2346
# Metric name in model.yaml -> (COCOeval_faster iouType, stats_as_dict label). Keypoint scoring keeps the 20
# highest-scoring people per image and has no small-object range.
METRICS = {
    "coco_keypoint_map": ("keypoints", "AP_all"),
    "coco_keypoint_ap50": ("keypoints", "AP_50"),
    "coco_keypoint_ap75": ("keypoints", "AP_75"),
    "coco_keypoint_ap_medium": ("keypoints", "AP_medium"),
    "coco_keypoint_ap_large": ("keypoints", "AP_large"),
    "coco_keypoint_ar": ("keypoints", "AR_all"),
    "coco_keypoint_ar50": ("keypoints", "AR_50"),
    "coco_keypoint_ar75": ("keypoints", "AR_75"),
    "coco_keypoint_ar_medium": ("keypoints", "AR_medium"),
    "coco_keypoint_ar_large": ("keypoints", "AR_large"),
    "coco_person_box_map": ("bbox", "AP_all"),
    "coco_person_box_ap50": ("bbox", "AP_50"),
}
MAX_DETECTIONS = {"keypoints": [20], "bbox": [1, 10, 100]}
# Decode images on worker threads while Neat processes the queued frames.
WORKERS = 4
PREFETCH = 8
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4
PULL_TIMEOUT_MS = 120_000


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])
        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))
        while pending:
            yield pending.popleft().result()


def scored_image_ids(ground_truth: COCO) -> list[int]:
    """Return the images with at least one person whose keypoints are labelled."""
    annotations = ground_truth.dataset["annotations"]
    labelled = {annotation["image_id"] for annotation in annotations if annotation["num_keypoints"]}
    if len(labelled) != SCORED_IMAGES:
        raise SystemExit(f"expected {SCORED_IMAGES} images with labelled keypoints, found {len(labelled)}")
    return sorted(labelled)


def coco_results(people: PosePredictions, image_id: int, category: int) -> list[dict]:
    """Return one COCO result per person: its box as x, y, width, height, its 17 keypoints and its score."""
    return [
        {
            "image_id": image_id,
            "category_id": category,
            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
            "keypoints": points.reshape(-1).tolist(),
            "score": float(score),
        }
        for (x1, y1, x2, y2), points, score in zip(people.boxes, people.keypoints, people.scores, strict=True)
    ]


def predict(model: Yolo26lPose, image_dir: Path, records: list[dict], category: int) -> tuple[list[dict], float]:
    """Queue frames on the model's configured runner, collect every person in dataset order and time the loop.

    The runner returns results in push order, so each result belongs to the oldest frame in flight. The timed loop
    includes image loading, runner startup and inference.
    """

    def load_image(record: dict) -> np.ndarray:
        image = decode_image((image_dir / record["file_name"]).read_bytes())

        # The model maps people onto the decoded image, and COCO scores them against the annotated size.
        annotated = (record["height"], record["width"])
        if image.shape[:2] != annotated:
            raise ValueError(f"{record['file_name']} decodes to {image.shape[:2]}, annotated as {annotated}")

        return image

    def collect() -> None:
        # Keep the frame tensor until its result arrives: the runner may still read it.
        record, _ = in_flight.popleft()
        sample = runner.pull(PULL_TIMEOUT_MS)
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no result for image {record['id']} within {PULL_TIMEOUT_MS} ms")

        people = model.people(sample.tensors, record["width"], record["height"])
        image_results.append(coco_results(people, record["id"], category))

        count = len(image_results)
        if count == 1 or count % 250 == 0 or count == total:
            ms_per_image = (time.monotonic() - started) * 1000 / count
            log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    image_results: list[list[dict]] = []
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
                in_flight.append((record, tensor))

        if runner is not None:
            runner.close_input()
            while in_flight:
                collect()

        elapsed = time.monotonic() - started
    finally:
        if runner is not None:
            runner.close()

    detections = [result for results in image_results for result in results]
    if not detections:
        raise SystemExit("the model produced no detections")

    return detections, elapsed


def score(ground_truth: COCO, results: COCO, iou_type: str, image_ids: list[int]) -> dict[str, float]:
    """Score one iouType and return its declared metrics; COCOeval reports -1 for an empty object-size range."""
    scorer = COCOeval_faster(ground_truth, results, iou_type, print_function=log)
    if list(scorer.params.maxDets) != MAX_DETECTIONS[iou_type]:
        raise ValueError(f"expected {iou_type} maxDets {MAX_DETECTIONS[iou_type]}, got {scorer.params.maxDets}")
    scorer.params.imgIds = image_ids
    scorer.evaluate()
    scorer.accumulate()
    scorer.summarize()
    labelled = scorer.stats_as_dict
    stats = {name: float(labelled[label]) for name, (kind, label) in METRICS.items() if kind == iou_type}
    empty = [name for name, value in stats.items() if value < 0]
    if empty:
        raise SystemExit(f"no ground-truth objects to score for: {', '.join(empty)}")
    return stats


def parse_mpks(values: list[str]) -> Path:
    mpks = dict(value.split("=", 1) for value in values)
    if set(mpks) != {"model"}:
        raise SystemExit("--mpk must name exactly model=<path>")
    return Path(mpks["model"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)
    dataset_id, dataset_dir = args.dataset.split("=", 1)
    dataset = Path(dataset_dir)
    mpk = parse_mpks(args.mpk)

    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset / ANNOTATIONS))
    available = scored_image_ids(ground_truth)
    image_ids = subset.sample(available, args.limit)
    records = ground_truth.loadImgs(image_ids)
    categories = ground_truth.getCatIds()
    if len(categories) != 1:
        raise SystemExit(f"expected the single COCO person category, found {categories}")

    with model_package("yolo26l_pose", {"model": mpk}) as model_package_dir, Yolo26lPose(model_package_dir) as model:
        detections, inference_seconds = predict(model, dataset / IMAGES, records, categories[0])

    started = time.monotonic()
    with contextlib.redirect_stdout(io.StringIO()):
        results = ground_truth.loadRes(detections)
    stats = score(ground_truth, results, "keypoints", image_ids) | score(ground_truth, results, "bbox", image_ids)
    scoring_seconds = time.monotonic() - started

    report = model_report.from_accuracy(
        {
            dataset_id: {
                "metrics": {name: stats[name] for name in METRICS},
                "split": IMAGES,
                "evaluated_samples": len(image_ids),
                "available_samples": len(available),
                "details": {
                    "detections": len(detections),
                    "inference_seconds": round(inference_seconds, 1),
                    "scoring_seconds": round(scoring_seconds, 1),
                },
            },
        }
    )
    report.save(args.output)
    measured = report.document["datasets"][dataset_id]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
