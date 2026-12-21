"""Measure BlazePose GHUM Heavy 3D's COCO keypoint AP and AR with its MPK on a Modalix board.

See docs/getting-started.md for DevKit setup and commands.

- Population: every non-crowd val2017 person with labelled keypoints, in the 2,346 images that hold one. --limit
  draws images.
- Transform: on the CPU, each person is cropped from its ground-truth box as a square 1.65 times the box's longer
  side, edge pixels repeated, and resized bilinearly to 256x256 RGB (calibration.crop_square, crop_pixels). Neat
  scales the crop's pixels to [0, 1]. The score leaves out person detection, the crop's rotation and the heatmap
  refinement.
- Metrics: COCOeval_faster keypoint AP and AR, with yolo26n_pose's settings, of the 17 COCO keypoints. They are the
  BlazePose landmarks in COCO_LANDMARKS (PoseLandmark in mediapipe/python/solutions/pose.py), mapped from the crop
  back to the image, each with its visibility probability, which COCO's keypoint similarity does not score. Each
  person is scored by its pose probability, without filtering crops.
"""

from __future__ import annotations

import contextlib
import io
import time
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
from calibration import INPUT_SIZE, crop_pixels, crop_square, decode_image
from faster_coco_eval import COCO, COCOeval_faster
from inference import BlazeposeGhumHeavy, Pose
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

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

ANNOTATIONS = "annotations/person_keypoints_val2017.json"
IMAGES = "val2017"
# Ultralytics' COCO-pose validation set: the val2017 images with at least one person whose keypoints are labelled.
SCORED_IMAGES = 2346
# BlazePose's nose, left and right eye, ear, shoulder, elbow, wrist, hip, knee and ankle, in COCO's keypoint order.
COCO_LANDMARKS = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
# Metric name in model.yaml -> COCOeval_faster stats_as_dict label. Keypoint scoring keeps the 20 highest-scoring
# people per image and has no small-object range.
METRICS = {
    "coco_keypoint_map": "AP_all",
    "coco_keypoint_ap50": "AP_50",
    "coco_keypoint_ap75": "AP_75",
    "coco_keypoint_ap_medium": "AP_medium",
    "coco_keypoint_ap_large": "AP_large",
    "coco_keypoint_ar": "AR_all",
    "coco_keypoint_ar50": "AR_50",
    "coco_keypoint_ar75": "AR_75",
    "coco_keypoint_ar_medium": "AR_medium",
    "coco_keypoint_ar_large": "AR_large",
}
MAX_DETECTIONS = [20]
# Crops on the board at once. At the bound, the oldest result is pulled before the next push.
QUEUE_DEPTH = 4

Crop = tuple[float, float, float, np.ndarray]


def load_dataset(dataset: Path, limit: int | None) -> tuple[COCO, list[int], int]:
    """The ground truth, the seeded sample of scored images, and how many images the protocol scores."""
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset / ANNOTATIONS))
    available = scored_image_ids(ground_truth)
    return ground_truth, subset.sample(available, limit), len(available)


def scored_image_ids(ground_truth: COCO) -> list[int]:
    """Return the images with at least one person whose keypoints are labelled."""
    annotations = ground_truth.dataset["annotations"]
    labelled = {annotation["image_id"] for annotation in annotations if annotation["num_keypoints"]}
    if len(labelled) != SCORED_IMAGES:
        raise SystemExit(f"expected {SCORED_IMAGES} images with labelled keypoints, found {len(labelled)}")
    return sorted(labelled)


def people(annotations: list[dict], image_ids: list[int]) -> dict[int, list[dict]]:
    """The scored people of each image: non-crowd person annotations with labelled keypoints."""
    scored: dict[int, list[dict]] = {image_id: [] for image_id in image_ids}
    for annotation in annotations:
        if annotation["image_id"] in scored and annotation["num_keypoints"] and not annotation["iscrowd"]:
            scored[annotation["image_id"]].append(annotation)
    return scored


def read_crops(path: Path, persons: list[dict]) -> list[Crop]:
    """Each person's square and its 256x256 uint8 crop, from one image read as RGB without EXIF rotation, as COCO is."""
    image = decode_image(path.read_bytes())
    return [(*square, crop_pixels(image, *square)) for square in (crop_square(person["bbox"]) for person in persons)]


def detection(image_id: int, category_id: int, pose: Pose, left: float, top: float, side: float) -> dict[str, Any]:
    """One person's COCO result: the 17 COCO keypoints mapped from its crop to the image, and its pose probability."""
    points = np.array([left, top]) + pose.landmarks[COCO_LANDMARKS, :2] * (side / INPUT_SIZE)
    keypoints = np.column_stack([points, pose.visibility[COCO_LANDMARKS]])
    return {
        "image_id": image_id,
        "category_id": category_id,
        "keypoints": keypoints.reshape(-1).tolist(),
        "score": pose.score,
    }


def person_category(ground_truth: COCO) -> int:
    categories = [record["id"] for record in ground_truth.dataset["categories"]]
    if len(categories) != 1:
        raise SystemExit(f"expected the single COCO person category, found {categories}")
    return categories[0]


def predict(
    model: BlazeposeGhumHeavy, dataset: Path, ground_truth: COCO, image_ids: Sequence[int]
) -> tuple[list[dict[str, Any]], float]:
    """Each scored person's COCO result, in image and annotation order, and the seconds the predictions took."""
    coco = ground_truth.dataset
    persons = people(coco["annotations"], list(image_ids))
    files = {record["id"]: record["file_name"] for record in coco["images"]}
    category_id = person_category(ground_truth)
    total = sum(len(persons[image_id]) for image_id in image_ids)

    def load_inputs(image_id: int) -> list[tuple[tuple[int, float, float, float], pyneat.Tensor]]:
        crops = read_crops(dataset / IMAGES / files[image_id], persons[image_id])
        return [((image_id, left, top, side), model.image_tensor(pixels)) for left, top, side, pixels in crops]

    def collect() -> None:
        (image_id, left, top, side), sample = queue.pull()
        outputs = [output.to_numpy(copy=True) for output in sample.tensors]
        pose = model.pose(outputs, INPUT_SIZE, INPUT_SIZE)
        detections.append(detection(image_id, category_id, pose, left, top, side))
        log_progress(len(detections), total, started, every=1000, unit="crops")

    detections: list[dict[str, Any]] = []
    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    started = time.monotonic()
    with RunnerQueue(model.model, options, timeout_ms=model.INFERENCE_TIMEOUT_MS) as queue:
        with closing(prefetched(load_inputs, list(image_ids))) as inputs:
            for crops in inputs:
                for item, tensor in crops:
                    if queue.full:
                        collect()
                    queue.push(tensor, item)

        queue.close_input()
        while queue.in_flight:
            collect()

    if len(detections) != total:
        raise RuntimeError(f"scored {len(detections)} of {total} people")

    return detections, time.monotonic() - started


def evaluate(ground_truth: COCO, detections: list[dict], image_ids: list[int]) -> dict[str, float]:
    """Score the keypoints and return the declared metrics; COCOeval reports -1 for an empty object-size range."""
    with contextlib.redirect_stdout(io.StringIO()):
        results = ground_truth.loadRes(detections)
    scorer = COCOeval_faster(ground_truth, results, "keypoints", print_function=log)
    if list(scorer.params.maxDets) != MAX_DETECTIONS:
        raise ValueError(f"expected keypoints maxDets {MAX_DETECTIONS}, got {scorer.params.maxDets}")
    scorer.params.imgIds = image_ids
    scorer.evaluate()
    scorer.accumulate()
    scorer.summarize()
    stats = {name: float(scorer.stats_as_dict[label]) for name, label in METRICS.items()}
    empty = [name for name, value in stats.items() if value < 0]
    if empty:
        raise SystemExit(f"no ground-truth people to score for: {', '.join(empty)}")
    return stats


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    mpk = parse_mpk(args.mpk)

    ground_truth, image_ids, available = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("blazepose_ghum_heavy", {"model": mpk}) as model_package_dir,
        # Each crop is 256x256.
        BlazeposeGhumHeavy(model_package_dir, max_image_width=INPUT_SIZE, max_image_height=INPUT_SIZE) as model,
    ):
        detections, inference_seconds = predict(model, args.dataset_dir, ground_truth, image_ids)

    metrics = evaluate(ground_truth, detections, image_ids)
    scores = [person["score"] for person in detections]
    save_accuracy_report(
        args.output,
        args.dataset_id,
        metrics,
        split=IMAGES,
        evaluated_samples=len(image_ids),
        available_samples=available,
        details={
            "people": len(detections),
            "inference_seconds": round(inference_seconds, 1),
            "distinct_pose_scores": len(set(scores)),
            "pose_scores_at_one": scores.count(1.0),
        },
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
