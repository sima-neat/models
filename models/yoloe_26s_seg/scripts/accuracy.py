"""Measure YOLOE-26-seg COCO mask AP and AR and box AP on a Modalix board with its text encoder, visual prompt encoder
and detector MPKs.

See docs/getting-started.md for DevKit setup and accuracy commands.

Protocol: Ultralytics 8.4.220's COCO segmentation validation thresholds (conf 0.001, IoU 0.7, max 300 detections),
with these differences. BoxDecode keeps a single label per cell, where Ultralytics' val NMS is multi_label, and every
image is a square 640x640 letterbox (rect=False), where val batches images by aspect ratio. Ultralytics resizes mask
logits to the input before it crops them; here BoxDecode crops 160x160 probabilities, and boxes are whole pixels.

- Split: the 5000 images of instances_val2017.json, scored per image. --limit scores a seeded sample.
- Prompts: the 80 COCO names in category-ID order, encoded once by the BF16 text encoder and saved beside the
  report as prompts_bf16.npz. Class index i maps to the i-th category ID.
- Transform: the class's prepare_image, a 640x640 letterbox with gray padding and RGB / 255, on images read without
  their EXIF orientation.
- Decoding: the detector's YOLO26 segmentation BoxDecode keeps the best class per cell (single label) and the top 300
  above 0.001 after class-wise NMS at IoU 0.7, with each one's 160x160 mask on the letterbox. The class's
  detections() maps the boxes to whole source pixels and restore_masks() resamples each mask bilinearly at the source
  pixels of its box and thresholds it at 0.5, as its infer() does. Masks are encoded as COCO RLE.
- Metrics: faster-coco-eval segm AP and AR at maxDets 1, 10 and 100, and bbox AP, both from one result set, over every
  sampled image, including those with no detection.
"""

# Copied from models/yoloe_26s/scripts/accuracy.py, with the mask scoring of models/yolo26s_seg/scripts/accuracy.py.

from __future__ import annotations

import contextlib
import io
import multiprocessing
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from faster_coco_eval import COCO, COCOeval_faster
from faster_coco_eval.core import mask as mask_util
from inference import PromptEmbeddings, Yoloe26sSeg
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from model_report.accuracy import (
    RunnerQueue,
    log_progress,
    parse_accuracy_args,
    parse_mpks,
    prefetched,
    save_accuracy_report,
)
from utils.accuracy_helpers import coco_stats, prompt_runtime_dirs, run_lengths, save_prompt_embeddings

# Host scoring and the FP32 baseline load without the DevKit runtime.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

MODEL_ID = Path(__file__).resolve().parents[1].name
COMPONENTS = ("text_encoder", "visual_prompt_encoder", "detector")
ANNOTATIONS = "annotations/instances_val2017.json"
IMAGES = "val2017"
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
# Images queued on the detector at once. Each keeps its input tensors alive until its output is pulled.
QUEUE_DEPTH = 4
# Restoring and encoding up to 300 masks per image is Python work, so it runs in processes beside inference.
MASK_WORKERS = 8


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
    model: Yoloe26sSeg,
    prompt_embeddings: PromptEmbeddings,
    image_dir: Path,
    records: list[dict],
    categories: np.ndarray,
) -> tuple[list[dict], float]:
    """Return every detection as a COCO result, in dataset order, and the seconds the loop took.

    The timed loop includes image loading, runner startup, inference, decoding, mask restoration and the worker
    processes' startup and shutdown.
    """

    def prepare_image(record: dict) -> tuple[np.ndarray, tuple[float, int, int, int, int]]:
        path = image_dir / record["file_name"]
        image = decode_rgb(path.read_bytes())

        # The model maps detections onto the decoded image, and COCO scores them against the annotated size.
        annotated = (record["height"], record["width"])
        if image.shape[:2] != annotated:
            raise ValueError(f"{record['file_name']} decodes to {image.shape[:2]}, annotated as {annotated}")

        return model.prepare_image(image)

    def collect() -> None:
        (name, record, geometry), sample = queue.pull()
        try:
            boxes, input_masks = model.detections(sample.tensors, geometry, prompt_embeddings)
        except Exception:
            log(f"Detector failed at {name}")
            raise

        restoring.append(workers.submit(coco_results, boxes, input_masks, geometry, record, categories))
        if len(restoring) > 2 * MASK_WORKERS:
            image_results.append(restoring.popleft().result())

        log_progress(len(image_results) + len(restoring), len(records), started)

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    image_results = []
    restoring = deque()
    started = time.monotonic()
    with RunnerQueue(model.detector, options, timeout_ms=model.INFERENCE_TIMEOUT_MS) as queue:
        spawn = multiprocessing.get_context("spawn")
        prepared_images = prefetched(prepare_image, records)
        with ProcessPoolExecutor(MASK_WORKERS, mp_context=spawn) as workers, contextlib.closing(prepared_images):
            for count, (record, (image, geometry)) in enumerate(zip(records, prepared_images, strict=True), start=1):
                inputs = model.detector_inputs(image, prompt_embeddings)
                if queue.full:
                    collect()

                name = f"image {count}/{len(records)}: {record['file_name']} (COCO id {record['id']})"
                queue.push(inputs, (name, record, geometry))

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


def decode_rgb(content: bytes) -> np.ndarray:
    """The image as HWC uint8 RGB, without applying its EXIF orientation, as calibration.preprocess_image reads it."""
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("cannot decode image")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def coco_results(
    boxes: np.ndarray,
    input_masks: np.ndarray,
    geometry: tuple[float, int, int, int, int],
    record: dict,
    categories: np.ndarray,
) -> list[dict]:
    """Restore one image's masks with the model's own step and return its COCO results, each with an RLE mask."""
    return coco_segmentations(boxes, Yoloe26sSeg.restore_masks(boxes, input_masks, geometry), record, categories)


def coco_segmentations(
    boxes: np.ndarray, masks: tuple[np.ndarray, ...], record: dict, categories: np.ndarray
) -> list[dict]:
    """Return one image's COCO results from whole-pixel source boxes and the masks covering them."""
    width, height = record["width"], record["height"]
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
    """Score masks and boxes from one result set on the sampled images, including those with no detection."""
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
    args = parse_accuracy_args(__doc__, argv)
    mpks = parse_mpks(args.mpk, COMPONENTS)

    log(f"OpenCV {cv2.__version__}, NumPy {np.__version__}")
    ground_truth, image_ids, available, prompt_names, categories = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)

    args.output.mkdir(parents=True, exist_ok=True)
    runtime_dirs = prompt_runtime_dirs(mpks, args.resources)

    with model_package(MODEL_ID, mpks, runtime_dirs) as model_package_dir, Yoloe26sSeg(model_package_dir) as model:
        prompt_embeddings = model.encode_prompts(prompt_names)
        save_prompt_embeddings(args.output / "prompts_bf16.npz", prompt_embeddings, categories)

        detections, inference_seconds = predict(
            model, prompt_embeddings, args.dataset_dir / IMAGES, records, categories
        )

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
            "inference_seconds": round(inference_seconds, 1),
            "scoring_seconds": round(scoring_seconds, 1),
        },
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
