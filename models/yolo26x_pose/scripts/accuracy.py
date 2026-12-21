r"""Measure YOLO26x-pose COCO keypoint and person-box AP and AR with its MPK on a Modalix board.

Set up the DevKit as in step 8 of docs/getting-started.md, then run from /media/nvme/neat-tests/yolo26x_pose:

    ~/pyneat/bin/python models/yolo26x_pose/scripts/accuracy.py \
        --mpk model=build/yolo26x_pose/w8a8/model/yolo26x_pose_w8a8_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/accuracy

It writes results/accuracy/model-report.json.

Evaluation protocol, after Ultralytics pose validation (https://docs.ultralytics.com/tasks/pose/) and the COCO
keypoint evaluation (https://cocodataset.org/#keypoints-eval):

- Split: COCO 2017 val images with at least one person whose keypoints are labelled, one image per sample, drawn by
  `subset.sample` when `--limit` is set.
- Transforms: decode to RGB ignoring EXIF orientation, as the annotations do. INT8 builds letterbox each frame to
  640x640 with fill 114 in Neat; BF16 builds letterbox on the CPU before Neat scales pixels to [0, 1].
- Decoding: Neat's YoloV26Pose decoder keeps up to 300 people scoring at least 0.001, Ultralytics' validation
  limits, with no NMS. Boxes and keypoints are whole original-image pixels, clipped to the image.
- Metrics: COCOeval keypoint AP and AR by OKS with 20 people per image, and person-box AP, over every sampled image,
  including images without a detection.
- Deviations: Ultralytics validates rectangular batches padded to a stride multiple and scores fractional
  coordinates. Here every frame fills the square 640x640 input that `infer()` uses, and coordinates are rounded.
"""

# Copied from models/yolo26n_pose/scripts/accuracy.py

from __future__ import annotations

import contextlib
import io
import time
from pathlib import Path

import numpy as np
from calibration import decode_image
from faster_coco_eval import COCO, COCOeval_faster
from inference import PosePredictions, Yolo26xPose
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from utils.accuracy_helpers import RunnerQueue, log_progress, parse_args, parse_mpks, prefetched, save_report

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
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4


def load_dataset(dataset: Path, limit: int | None) -> tuple[COCO, list[int], int, int]:
    """Return the ground truth, the sampled image IDs, the number they are drawn from and the person category ID."""
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset / ANNOTATIONS))

    available = scored_image_ids(ground_truth)
    image_ids = subset.sample(available, limit)

    categories = ground_truth.getCatIds()
    if len(categories) != 1:
        raise SystemExit(f"expected the single COCO person category, found {categories}")

    return ground_truth, image_ids, len(available), categories[0]


def scored_image_ids(ground_truth: COCO) -> list[int]:
    """Return the images with at least one person whose keypoints are labelled."""
    annotations = ground_truth.dataset["annotations"]
    labelled = {annotation["image_id"] for annotation in annotations if annotation["num_keypoints"]}
    if len(labelled) != SCORED_IMAGES:
        raise SystemExit(f"expected {SCORED_IMAGES} images with labelled keypoints, found {len(labelled)}")

    return sorted(labelled)


def predict(model: Yolo26xPose, image_dir: Path, records: list[dict], category: int) -> tuple[list[dict], float]:
    """Return every person as a COCO result, in dataset order, and the seconds the loop took.

    The timed loop includes image loading, runner startup, inference and decoding.
    """

    def load_image(record: dict) -> np.ndarray:
        image = decode_image((image_dir / record["file_name"]).read_bytes())

        # The model maps people onto the decoded image, and COCO scores them against the annotated size.
        annotated = (record["height"], record["width"])
        if image.shape[:2] != annotated:
            raise ValueError(f"{record['file_name']} decodes to {image.shape[:2]}, annotated as {annotated}")

        return image

    def collect() -> None:
        """Decode the oldest queued result into COCO results."""
        record, sample = queue.pull()
        people = model.people(sample.tensors, record["width"], record["height"])
        image_results.append(coco_results(people, record["id"], category))
        log_progress(len(image_results), len(records), started)

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    image_results = []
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

    detections = [result for results in image_results for result in results]
    if not detections:
        raise SystemExit("the model produced no detections")

    return detections, elapsed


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


def evaluate(ground_truth: COCO, detections: list[dict], image_ids: list[int]) -> tuple[dict[str, float], float]:
    """Score keypoints and person boxes from one result set on the sampled images, and time the scoring."""
    started = time.monotonic()
    with contextlib.redirect_stdout(io.StringIO()):
        results = ground_truth.loadRes(detections)

    stats = score(ground_truth, results, "keypoints", image_ids) | score(ground_truth, results, "bbox", image_ids)
    scoring_seconds = time.monotonic() - started

    return stats, scoring_seconds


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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv, __doc__)
    mpk = parse_mpks(args.mpk)

    ground_truth, image_ids, available, category = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)

    with model_package("yolo26x_pose", {"model": mpk}) as model_package_dir, Yolo26xPose(model_package_dir) as model:
        detections, inference_seconds = predict(model, args.dataset_dir / IMAGES, records, category)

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
