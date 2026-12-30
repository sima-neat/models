"""Measure RetinaFace MobileNet 0.25 WIDER FACE average precision on a Modalix board. See docs/getting-started.md.

Evaluation protocol, after the WIDER FACE benchmark (http://shuoyang1213.me/WIDERFACE/) and upstream's evaluation
(https://github.com/biubug6/Pytorch_Retinaface/tree/b984b4b775b2c4dced95c1eadd195a5c7d32a60b/widerface_evaluate):
- Split: WIDER FACE val, one image per sample, drawn by `subset.sample` when `--limit` is set.
- Transforms: decode ignoring EXIF orientation and pass RGB to `infer()`'s model. Neat converts to BGR, letterboxes
  onto the center of a gray 114 640x640 input, and subtracts the BGR mean.
- Decoding: the class decodes the nine heads on the CPU, keeps scores above 0.02, runs NMS at IoU 0.4 over the best
  5000 and returns up to 750 faces in original image pixels.
- Metrics: the benchmark's average precision on its Easy, Medium and Hard face lists, over every sampled image. An
  image without a detection scores one placeholder box, as OpenCV Zoo's port of the benchmark does.
- Deviation: upstream scores each image at its original size, which finds the small faces a 640x640 input shrinks
  away. Its published scores are therefore higher, most of all on Hard. Upstream's evaluation also takes every
  score above 0.02 into NMS and keeps every survivor, where this decoder stops at 5000 and 750 as upstream's
  detect.py does. Its NMS counts both edge pixels of boxes in image pixels, and this one measures plain overlap in
  input pixels. Boxes keep their fractional corners, where upstream rounds them down to whole pixels. Upstream's
  evaluation skips an image without a detection, where this one scores the placeholder.
"""

from __future__ import annotations

import contextlib
import time
from pathlib import Path

import numpy as np
from calibration import decode_image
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
from utils.accuracy_helpers import DIFFICULTIES, GroundTruth, average_precision, read_ground_truth

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import RetinafaceMobilenet_0_25
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

DATASET = "wider-face-val"
SPLIT = "val"
IMAGES = "WIDER_val/images"
GROUND_TRUTH = "eval_tools/ground_truth"
# Metric name in model.yaml -> the benchmark's difficulty.
METRICS = {f"widerface_ap_{difficulty}": difficulty for difficulty in DIFFICULTIES}
# Frames in flight on the runner, as YOLO26n's measured accuracy loop keeps.
QUEUE_DEPTH = 4
# An image without a detection scores this [x1, y1, x2, y2, score] row, as OpenCV Zoo's port of the benchmark does, so
# every model scored on WIDER FACE here follows one convention.
PLACEHOLDER = np.array([[10.0, 10.0, 30.0, 30.0, 0.002]])


def load_dataset(dataset_dir: Path, limit: int | None) -> tuple[Path, GroundTruth, list[str], int]:
    # The archive extracts to one wider-face-val/ folder. Take that folder or the directory holding it.
    root = dataset_dir / DATASET if (dataset_dir / DATASET).is_dir() else dataset_dir
    ground_truth = read_ground_truth(root / GROUND_TRUTH)

    available = sorted(ground_truth.boxes)
    names = subset.sample(available, limit)

    return root, ground_truth, names, len(available)


def predict(model: RetinafaceMobilenet_0_25, image_dir: Path, names: list[str]) -> tuple[dict[str, np.ndarray], float]:
    """Return each image's faces by name and end-to-end loop seconds."""

    def load_image(name: str) -> np.ndarray:
        return decode_rgb((image_dir / name).read_bytes())

    def collect() -> None:
        (name, width, height), sample = queue.pull()
        predictions[name] = model.faces(sample.tensors, width, height)
        log_progress(len(predictions), len(names), started)

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    predictions: dict[str, np.ndarray] = {}
    started = time.monotonic()
    with RunnerQueue(model.model, options) as queue:
        with contextlib.closing(prefetched(load_image, names)) as images:
            for name, image in zip(names, images, strict=True):
                tensor = model.frame_tensor(image)
                if queue.full:
                    collect()
                queue.push(tensor, (name, image.shape[1], image.shape[0]))

        queue.close_input()
        while queue.in_flight:
            collect()

        elapsed = time.monotonic() - started

    if not any(len(faces) for faces in predictions.values()):
        raise SystemExit("the model produced no detections")

    return predictions, elapsed


def decode_rgb(content: bytes) -> np.ndarray:
    """Decode an image as calibration does and reverse its BGR channels into the RGB frame infer() takes."""
    image = decode_image(content)
    return np.ascontiguousarray(image[:, :, ::-1])


def evaluate(
    ground_truth: GroundTruth, predictions: dict[str, np.ndarray], names: list[str]
) -> tuple[dict[str, float], float]:
    """Score the faces of the sampled images on each difficulty. An image with no detection scores PLACEHOLDER."""
    started = time.monotonic()
    scored = {name: predictions[name] if len(predictions[name]) else PLACEHOLDER for name in names}

    stats = {}
    for metric, difficulty in METRICS.items():
        counted = ground_truth.counted[difficulty]
        # Recall divides by every counted face of the sampled images, found or not.
        faces = sum(len(counted[name]) for name in names)
        if not faces:
            raise SystemExit(f"no ground-truth faces to score for: {metric}")

        stats[metric] = average_precision(scored, ground_truth.boxes, counted, names, faces)

    scoring_seconds = time.monotonic() - started

    return stats, scoring_seconds


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    mpk = parse_mpk(args.mpk)

    root, ground_truth, names, available = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("retinaface_mobilenet_0_25", {"model": mpk}) as model_package_dir,
        # WIDER FACE images are 1024 wide and up to 5541 tall, so the model takes Neat's largest source image.
        RetinafaceMobilenet_0_25(
            model_package_dir,
            max_frame_width=RetinafaceMobilenet_0_25.MAX_SOURCE_SIDE,
            max_frame_height=RetinafaceMobilenet_0_25.MAX_SOURCE_SIDE,
        ) as model,
    ):
        predictions, inference_seconds = predict(model, root / IMAGES, names)

    stats, scoring_seconds = evaluate(ground_truth, predictions, names)

    save_accuracy_report(
        args.output,
        args.dataset_id,
        stats,
        split=SPLIT,
        evaluated_samples=len(names),
        available_samples=available,
        details={
            "detections": sum(len(faces) for faces in predictions.values()),
            "inference_seconds": round(inference_seconds, 1),
            "scoring_seconds": round(scoring_seconds, 1),
        },
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
