r"""Measure YOLO-World M COCO bounding-box AP and AR with its text encoder and detector MPKs on a Modalix board.

Set up the DevKit as in step 8 of docs/getting-started.md, then run from /media/nvme/neat-tests/yolo_world_m:

    build=build/yolo_world_m/w16a16_w8a8_mixed
    ~/pyneat/bin/python models/yolo_world_m/scripts/accuracy.py \
        --mpk text_encoder=$build/text_encoder/yolo_world_m_w16a16_w8a8_mixed_text_encoder_mpk.tar.gz \
        --mpk detector=$build/detector/yolo_world_m_w16a16_w8a8_mixed_detector_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/accuracy

It writes results/accuracy/model-report.json.

Protocol, after Ultralytics' COCO validation of YOLO-Worldv2 (https://docs.ultralytics.com/models/yolo-world/):

- Split: the 5000 images of instances_val2017.json, scored per image. --limit scores a seeded sample.
- Prompts: the 80 COCO names in category-ID order, encoded once by the BF16 text encoder and saved as
  prompts_bf16.npz for the FP32 baseline. Class index i maps to the i-th category ID.
- Transform: YoloWorldM.prepare_image, a 640x640 letterbox with gray padding and RGB / 255, on images read without
  their EXIF orientation.
- Decoding: the detector's YOLOv8 BoxDecode keeps the top 300 above 0.001 after per-class NMS at IoU 0.7, and
  YoloWorldM.detections maps the boxes to source pixels, as YoloWorldM.infer() does.
- Metrics: faster-coco-eval bbox AP and AR at maxDets 1, 10 and 100 over every sampled image, including those with
  no detection.
"""

# Copied from models/yolo_world_s/scripts/accuracy.py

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
from typing import Any

import cv2
import model_report
import numpy as np
from faster_coco_eval import COCO, COCOeval_faster
from model_inputs import subset
from model_inputs.package import model_package, runtime_directory
from model_report import log

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import PromptEmbeddings, YoloWorldM
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

ANNOTATIONS = "annotations/instances_val2017.json"
IMAGES = "val2017"
COCO_CLASS_COUNT = 80
COMPONENTS = ("text_encoder", "detector")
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
# Images decode and letterbox on worker threads while the MPK runs. OpenCV releases the GIL while it works.
WORKERS = 4
PREFETCH = 8
# Images queued on the detector at once. Each keeps its input tensors alive until its output is pulled.
QUEUE_DEPTH = 4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=<path>; text_encoder and detector")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", type=Path, help="package root; prompt_assets default to the MPK location")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be <id>=<extracted directory>")

    dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_id = dataset_id
    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(values) != len(COMPONENTS) or set(mpks) != set(COMPONENTS) or not all(mpks.values()):
        raise SystemExit("--mpk must name exactly text_encoder=<path> and detector=<path>")

    return {name: Path(path) for name, path in mpks.items()}


def load_dataset(dataset: Path, limit: int | None) -> tuple[COCO, list[int], int, list[str], np.ndarray]:
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset / ANNOTATIONS))

    available = sorted(ground_truth.getImgIds())
    image_ids = subset.sample(available, limit)

    # Ultralytics numbers the 80 COCO classes in category-id order. Slot i holds the i-th category's name.
    category_records = sorted(ground_truth.dataset["categories"], key=lambda row: row["id"])
    categories = np.array([row["id"] for row in category_records])
    if len(categories) != COCO_CLASS_COUNT:
        raise SystemExit(f"expected {COCO_CLASS_COUNT} COCO categories, found {len(categories)}")

    prompt_names = [row["name"] for row in category_records]

    return ground_truth, image_ids, len(available), prompt_names, categories


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        try:
            for item in items[PREFETCH:]:
                yield pending.popleft().result()
                pending.append(pool.submit(load, item))

            while pending:
                yield pending.popleft().result()
        finally:
            # On an early exit, skip the images not started yet. The pool still waits for those in progress.
            for future in pending:
                future.cancel()


def decode_rgb(content: bytes) -> np.ndarray:
    """The image as HWC uint8 RGB, without applying its EXIF orientation, as calibration.preprocess_image reads it."""
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("cannot decode image")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def coco_rows(boxes: np.ndarray, image_id: int, categories: np.ndarray) -> np.ndarray:
    """Map source corners and name indices to COCO [image_id, x, y, w, h, score, category_id]."""
    x1, y1, x2, y2, scores, labels = boxes.astype(np.float64).T
    ids = np.full(len(boxes), image_id)

    return np.column_stack((ids, x1, y1, x2 - x1, y2 - y1, scores, categories[labels.astype(int)]))


def predict(
    model: YoloWorldM,
    prompt_embeddings: PromptEmbeddings,
    image_dir: Path,
    records: list[dict],
    categories: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Queue every image on the detector and collect its predictions in dataset order. The timer includes image
    loading."""

    def prepare_image(record: dict) -> tuple[np.ndarray, tuple[float, int, int, int, int]]:
        path = image_dir / record["file_name"]
        return model.prepare_image(decode_rgb(path.read_bytes()))

    def name(count: int, record: dict) -> str:
        return f"image {count}/{total}: {record['file_name']} (COCO id {record['id']})"

    def collect(runner: Any) -> None:
        """Pull the oldest queued image's output. The runner returns outputs in push order."""
        count, record, geometry, inputs = queued.popleft()
        result = runner.pull(model.INFERENCE_TIMEOUT_MS)
        if result is None or not result.tensors:
            raise RuntimeError(f"no detector output within {model.INFERENCE_TIMEOUT_MS} ms for {name(count, record)}")

        try:
            boxes = model.detections(result.tensors, geometry, prompt_embeddings)
        except Exception:
            log(f"Detector failed at {name(count, record)}")
            raise

        rows.append(coco_rows(boxes, record["id"], categories))

        if count == 1 or count % 250 == 0 or count == total:
            ms_per_image = (time.monotonic() - started) * 1000 / count
            log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")

    run_options = pyneat.RunOptions()
    run_options.queue_depth = QUEUE_DEPTH

    rows = []
    total = len(records)
    queued = deque()
    runner = None

    started = time.monotonic()
    try:
        with contextlib.closing(prefetched(prepare_image, records)) as prepared_images:
            for count, (record, (image, geometry)) in enumerate(zip(records, prepared_images, strict=True), start=1):
                inputs = model.detector_inputs(image, prompt_embeddings)
                if runner is None:
                    runner = model.detector.build(inputs, run_options=run_options)

                if len(queued) == QUEUE_DEPTH:
                    collect(runner)

                if not runner.push(inputs):
                    raise RuntimeError(f"the detector rejected {name(count, record)}")
                queued.append((count, record, geometry, inputs))

        if runner is not None:
            runner.close_input()

        while queued:
            collect(runner)

        elapsed = time.monotonic() - started
    finally:
        if runner is not None:
            runner.close()

    if not any(len(row) for row in rows):
        raise SystemExit("the model produced no detections")

    return np.concatenate(rows), elapsed


def coco_stats(scorer: COCOeval_faster) -> dict[str, float]:
    """Return every declared metric by its COCOeval label; COCOeval reports -1 for an empty object-size range."""
    if list(scorer.params.maxDets) != MAX_DETECTIONS:
        raise ValueError(f"expected COCOeval maxDets {MAX_DETECTIONS}, got {scorer.params.maxDets}")

    labelled = scorer.stats_as_dict
    stats = {name: float(labelled[label]) for name, label in METRICS.items()}

    empty = [name for name, value in stats.items() if value < 0]
    if empty:
        raise SystemExit(f"no ground-truth objects to score for: {', '.join(empty)}")

    return stats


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

    stats = coco_stats(scorer)
    scoring_seconds = time.monotonic() - started

    return stats, scoring_seconds


def save_report(
    args: argparse.Namespace, stats: dict[str, float], evaluated: int, available: int, details: dict
) -> None:
    """Save model-report.json and print the rounded metrics as the last line on stdout."""
    report = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": stats,
                "split": IMAGES,
                "evaluated_samples": evaluated,
                "available_samples": available,
                "details": details,
            }
        }
    )
    report.save(args.output)

    measured = report.document["datasets"][args.dataset_id]["metrics"]
    rounded = {name: round(value, 4) for name, value in measured.items()}
    print(json.dumps(rounded))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpks = parse_mpks(args.mpk)

    log(f"OpenCV {cv2.__version__}, NumPy {np.__version__}")
    ground_truth, image_ids, available, prompt_names, categories = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)

    args.output.mkdir(parents=True, exist_ok=True)
    runtime_dirs = {
        "prompt_assets": runtime_directory(
            mpks["text_encoder"],
            args.resources,
            component="text_encoder",
            folder="prompt_assets",
            marker="tokenizer.json",
        )
    }

    with model_package("yolo_world_m", mpks, runtime_dirs) as model_package_dir, YoloWorldM(model_package_dir) as model:
        prompt_embeddings = model.encode_prompts(prompt_names)
        np.savez(
            args.output / "prompts_bf16.npz",
            text_embeddings=prompt_embeddings.vectors[None],
            prompt_mask=prompt_embeddings.mask[None],
            category_ids=categories,
        )

        detections, inference_seconds = predict(
            model, prompt_embeddings, args.dataset_dir / IMAGES, records, categories
        )

    stats, scoring_seconds = evaluate(ground_truth, detections, image_ids)

    details = {
        "detections": len(detections),
        "inference_seconds": round(inference_seconds, 1),
        "scoring_seconds": round(scoring_seconds, 1),
    }
    save_report(args, stats, len(image_ids), available, details)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
