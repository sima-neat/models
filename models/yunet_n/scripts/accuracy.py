"""Score YuNet-n's faces on the WIDER FACE validation split's easy, medium and hard subsets on a DevKit.

See docs/getting-started.md for DevKit setup. Neat letterboxes each image to 640x640 with zero padding and BGR pixel
values; an image over 4096 pixels on a side first shrinks on the host by the smallest whole factor that fits. The class
decodes the 12 raw head maps as OpenCV's FaceDetectorYN does, keeps faces by NMS at OpenCV Zoo's YuNet settings and
maps them back through the letterbox. Boxes are rounded to 0.1 pixel and scores to three decimals, as OpenCV Zoo does,
and scored with the official WIDER FACE evaluation.

The evaluation is ported from OpenCV Zoo's tools/eval/datasets/widerface.py (opencv/opencv_zoo at
48b10fa505aeb51fbd127fc60a5c660040e823b7, Apache-2.0), a Python port of the official MATLAB evaluation. It keeps that
code's conventions, so OpenCV Zoo's published YuNet scores reproduce:
- every score is rescaled to [0, 1] by the minimum and maximum over the whole set;
- an image without detections contributes one placeholder detection, [10, 10, 20, 20] with score 0.002;
- in each image, every detection in descending score order takes the ground-truth face it overlaps most; at IoU 0.5 or
  more it recalls that face, or is ignored when the face is outside the subset scored;
- precision and recall are sampled at 1000 score thresholds, and AP is the area under the VOC precision envelope.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from inference import Faces, YunetN
from model_inputs import subset
from model_inputs.package import model_package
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

DATASET = "wider-face-val"
IMAGES = "WIDER_val/images"
GROUND_TRUTH = "eval_tools/ground_truth"
# The official WIDER FACE evaluation's subsets, match IoU, score thresholds and placeholder detection.
SETTINGS = ("easy", "medium", "hard")
IOU_THRESHOLD = 0.5
THRESHOLDS = 1000
PLACEHOLDER = np.array([[10.0, 10.0, 20.0, 20.0, 0.002]])
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4


def load_dataset(dataset_dir: Path, limit: int | None) -> tuple[Path, list[tuple[str, str, np.ndarray, dict]], int]:
    """The extracted folder, the sampled images' ground truth in the official order, and the number available."""
    # The archive extracts to one wider-face-val/ folder; take that folder or the directory holding it.
    root = dataset_dir / DATASET if (dataset_dir / DATASET).is_dir() else dataset_dir
    for required in (IMAGES, GROUND_TRUTH):
        if not (root / required).is_dir():
            raise SystemExit(f"{root} has no {required}/")

    ground_truth = load_ground_truth(root)
    return root, subset.sample(ground_truth, limit), len(ground_truth)


def read_rgb(root: Path, event: str, name: str) -> np.ndarray:
    """One validation image as HWC uint8 RGB, ignoring EXIF orientation as the WIDER FACE boxes do."""
    path = root / IMAGES / event / f"{name}.jpg"
    bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError(f"could not decode image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def widerface_rows(faces: Faces) -> np.ndarray:
    """[x, y, w, h, score] rows, rounded as OpenCV Zoo rounds them: boxes to 0.1 pixel, scores to 0.001."""
    return np.concatenate([np.round(faces.boxes, 1), np.round(faces.scores, 3)[:, None]], axis=1)


def predict(model: YunetN, root: Path, items: list[tuple[str, str]]) -> tuple[dict[tuple[str, str], np.ndarray], float]:
    """Every image's detections keyed by (event, image name), including empty ones, and the inference time."""

    def load_image(item: tuple[str, str]) -> tuple[Any, int, int]:
        frame = read_rgb(root, *item)
        height, width = frame.shape[:2]
        return model.frame_tensor(frame), width, height

    def collect() -> None:
        (item, width, height), sample = queue.pull()
        detections[item] = widerface_rows(model.faces(sample.tensors, width, height))
        log_progress(len(detections), len(items), started, every=500)

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH
    detections: dict[tuple[str, str], np.ndarray] = {}
    started = time.monotonic()

    with RunnerQueue(model.model, options) as queue:
        with contextlib.closing(prefetched(load_image, items)) as images:
            for item, (tensor, width, height) in zip(items, images, strict=True):
                if queue.full:
                    collect()
                queue.push(tensor, (item, width, height))

        queue.close_input()
        while queue.in_flight:
            collect()

    if len(detections) != len(items):
        raise RuntimeError(f"predicted {len(detections)} of {len(items)} images")
    return detections, time.monotonic() - started


def load_ground_truth(root: Path) -> list[tuple[str, str, np.ndarray, dict[str, np.ndarray]]]:
    """Each validation image as (event, image name, face boxes [x, y, w, h], 1-based indices each subset scores)."""
    from scipy.io import loadmat

    directory = root / GROUND_TRUTH
    faces = loadmat(str(directory / "wider_face_val.mat"))
    subsets = {setting: loadmat(str(directory / f"wider_{setting}_val.mat"))["gt_list"] for setting in SETTINGS}
    images = []
    for index, event in enumerate(faces["event_list"]):
        boxes = faces["face_bbx_list"][index][0]
        for position, item in enumerate(faces["file_list"][index][0]):
            keep = {setting: subsets[setting][index][0][position][0].astype(int).ravel() for setting in SETTINGS}
            images.append((str(event[0][0]), str(item[0][0]), boxes[position][0].astype(float), keep))
    return images


def _overlaps(boxes: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """IoU of [x1, y1, x2, y2] boxes against faces, counting pixels inclusively as the official evaluation does."""
    top_left = np.maximum(boxes[:, np.newaxis, 0:2], faces[:, 0:2])
    bottom_right = np.minimum(boxes[:, np.newaxis, 2:4], faces[:, 2:4])
    inner = np.prod(bottom_right - top_left + 1, axis=2) * (top_left < bottom_right).all(axis=2)
    box_area = np.prod(boxes[:, 2:4] - boxes[:, 0:2] + 1, axis=1)
    face_area = np.prod(faces[:, 2:4] - faces[:, 0:2] + 1, axis=1)
    return inner / (box_area[:, np.newaxis] + face_area - inner)


def _match(detections: np.ndarray, faces: np.ndarray, ignore: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per detection, the faces recalled so far, and whether it is a counted proposal (1) or ignored (-1)."""
    boxes, targets = detections[:, :4].copy(), faces.copy()
    boxes[:, 2:4] += boxes[:, 0:2]
    targets[:, 2:4] += targets[:, 0:2]
    overlaps = _overlaps(boxes, targets)
    recalled_so_far = np.zeros(len(detections))
    recalled = np.zeros(len(faces))
    proposals = np.ones(len(detections))
    for row in range(len(detections)):
        best = overlaps[row].argmax()
        if overlaps[row, best] >= IOU_THRESHOLD:
            if ignore[best] == 0:
                recalled[best] = -1
                proposals[row] = -1
            elif recalled[best] == 0:
                recalled[best] = 1
        recalled_so_far[row] = np.count_nonzero(recalled == 1)
    return recalled_so_far, proposals


def _image_curve(detections: np.ndarray, proposals: np.ndarray, recalled_so_far: np.ndarray) -> np.ndarray:
    """Per score threshold: the counted proposals and the recalled faces among detections at or above it."""
    curve = np.zeros((THRESHOLDS, 2))
    for step in range(THRESHOLDS):
        above = np.where(detections[:, 4] >= 1 - (step + 1) / THRESHOLDS)[0]
        if len(above):
            last = above[-1]
            curve[step] = np.count_nonzero(proposals[: last + 1] == 1), recalled_so_far[last]
    return curve


def _voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    for index in range(precision.size - 1, 0, -1):
        precision[index - 1] = max(precision[index - 1], precision[index])
    changes = np.where(recall[1:] != recall[:-1])[0]
    return float(np.sum((recall[changes + 1] - recall[changes]) * precision[changes + 1]))


def evaluate(
    detections: Mapping[tuple[str, str], np.ndarray],
    ground_truth: list[tuple[str, str, np.ndarray, dict[str, np.ndarray]]],
) -> dict[str, float]:
    """WIDER FACE AP per subset over the ground truth's images, for detections keyed by (event, image name), each an
    array of [x, y, w, h, score] rows. An image without detections scores the placeholder."""
    rows = {}
    for event, name, _, _ in ground_truth:
        found = np.asarray(detections.get((event, name), np.zeros((0, 5))), dtype=float).reshape(-1, 5)
        found = found if len(found) else PLACEHOLDER.copy()
        rows[event, name] = found[np.argsort(-found[:, 4], kind="stable")]
    scores = np.concatenate([found[:, 4] for found in rows.values()])
    low, spread = scores.min(), scores.max() - scores.min()
    for found in rows.values():
        # Equal scores, such as a single detection or only placeholders, all rank at the top threshold.
        found[:, 4] = (found[:, 4] - low) / spread if spread else 1.0
    aps = {}
    for setting in SETTINGS:
        curve, faces_scored = np.zeros((THRESHOLDS, 2)), 0
        for event, name, faces, keep in ground_truth:
            faces_scored += len(keep[setting])
            found = rows[event, name]
            if not len(faces):
                continue
            ignore = np.zeros(len(faces))
            if len(keep[setting]):
                ignore[keep[setting] - 1] = 1
            recalled_so_far, proposals = _match(found, faces, ignore)
            curve += _image_curve(found, proposals, recalled_so_far)
        if not faces_scored:
            raise ValueError(f"the scored images hold no {setting} faces; score more images")
        aps[f"widerface_ap_{setting}"] = _voc_ap(curve[:, 1] / faces_scored, curve[:, 1] / curve[:, 0])
    return aps


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    if args.dataset_id != DATASET:
        raise SystemExit(f"--dataset must name {DATASET}=<extracted directory>")

    mpk = parse_mpk(args.mpk)

    root, ground_truth, available = load_dataset(args.dataset_dir, args.limit)
    items = [(event, name) for event, name, _, _ in ground_truth]

    # WIDER FACE images are 1024 pixels wide at varying heights, so Neat takes any image size it resizes.
    with (
        model_package("yunet_n", {"model": mpk}) as model_package_dir,
        YunetN(
            model_package_dir, max_frame_width=YunetN.MAX_SOURCE_SIDE, max_frame_height=YunetN.MAX_SOURCE_SIDE
        ) as model,
    ):
        detections, inference_seconds = predict(model, root, items)

    metrics = evaluate(detections, ground_truth)

    save_accuracy_report(
        args.output,
        args.dataset_id,
        metrics,
        split="validation",
        evaluated_samples=len(items),
        available_samples=available,
        details={
            "detections": sum(len(rows) for rows in detections.values()),
            "protocol": f"{YunetN.INPUT_SIZE}x{YunetN.INPUT_SIZE} Neat letterbox with zero padding, BGR pixel values; "
            f"FaceDetectorYN decode; score threshold {YunetN.SCORE_THRESHOLD}, NMS IoU {YunetN.NMS_THRESHOLD}, "
            f"top {YunetN.TOP_K}",
            "inference_seconds": round(inference_seconds, 1),
        },
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
