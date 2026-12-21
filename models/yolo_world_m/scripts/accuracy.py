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
- Prompts: the 80 COCO names in category-ID order, encoded once by the BF16 text encoder and saved beside the
  report as prompts_bf16.npz. Class index i maps to the i-th category ID.
- Transform: YoloWorldM.prepare_image, a 640x640 letterbox with gray padding and RGB / 255, on images read without
  their EXIF orientation.
- Decoding: the detector's YOLOv8 BoxDecode keeps the top 300 above 0.001 after per-class NMS at IoU 0.7, and
  YoloWorldM.detections maps the boxes to source pixels, as YoloWorldM.infer() does.
- Metrics: faster-coco-eval bbox AP and AR at maxDets 1, 10 and 100 over every sampled image, including those with
  no detection.
"""

# Copied from models/yolo_world_s/scripts/accuracy.py

from __future__ import annotations

import contextlib
import io
import time
from pathlib import Path

import cv2
import numpy as np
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
    prompt_runtime_dirs,
    save_prompt_embeddings,
    save_report,
)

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
# Images queued on the detector at once. Each keeps its input tensors alive until its output is pulled.
QUEUE_DEPTH = 4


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


def predict(
    model: YoloWorldM,
    prompt_embeddings: PromptEmbeddings,
    image_dir: Path,
    records: list[dict],
    categories: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return COCO rows in dataset order and the seconds the loop took.

    The timed loop includes image loading, runner startup, inference and decoding.
    """

    def prepare_image(record: dict) -> tuple[np.ndarray, tuple[float, int, int, int, int]]:
        path = image_dir / record["file_name"]
        return model.prepare_image(decode_rgb(path.read_bytes()))

    def collect() -> None:
        """Decode the oldest queued result into COCO rows."""
        name, (record, geometry), sample = queue.pull()
        try:
            boxes = model.detections(sample.tensors, geometry, prompt_embeddings)
        except Exception:
            log(f"Detector failed at {name}")
            raise

        rows.append(coco_rows(boxes, record["id"], categories))
        log_progress(len(rows), len(records), started)

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    rows = []
    started = time.monotonic()
    with RunnerQueue(model.detector, options, model.INFERENCE_TIMEOUT_MS) as queue:
        with contextlib.closing(prefetched(prepare_image, records)) as prepared_images:
            for count, (record, (image, geometry)) in enumerate(zip(records, prepared_images, strict=True), start=1):
                inputs = model.detector_inputs(image, prompt_embeddings)
                if queue.full:
                    collect()

                name = f"image {count}/{len(records)}: {record['file_name']} (COCO id {record['id']})"
                queue.push(inputs, name, (record, geometry))

        queue.close_input()
        while queue.in_flight:
            collect()

        elapsed = time.monotonic() - started

    if not any(len(row) for row in rows):
        raise SystemExit("the model produced no detections")

    return np.concatenate(rows), elapsed


def decode_rgb(content: bytes) -> np.ndarray:
    """The image as HWC uint8 RGB, without applying its EXIF orientation, as calibration.preprocess_image reads it."""
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("cannot decode image")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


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
    mpks = parse_mpks(args.mpk)

    log(f"OpenCV {cv2.__version__}, NumPy {np.__version__}")
    ground_truth, image_ids, available, prompt_names, categories = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)

    args.output.mkdir(parents=True, exist_ok=True)
    runtime_dirs = prompt_runtime_dirs(mpks, args.resources)

    with model_package("yolo_world_m", mpks, runtime_dirs) as model_package_dir, YoloWorldM(model_package_dir) as model:
        prompt_embeddings = model.encode_prompts(prompt_names)
        save_prompt_embeddings(args.output / "prompts_bf16.npz", prompt_embeddings, categories)

        detections, inference_seconds = predict(
            model, prompt_embeddings, args.dataset_dir / IMAGES, records, categories
        )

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
