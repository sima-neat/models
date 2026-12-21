r"""Measure RF-DETR Seg Medium COCO mask and box AP with both MPKs on a Modalix board.

Set up the DevKit as in step 8 of docs/getting-started.md, then run from /media/nvme/neat-tests/rf_detr_seg_medium:

    build=build/rf_detr_seg_medium/w8a16_w16a16
    ~/pyneat/bin/python models/rf_detr_seg_medium/scripts/accuracy.py \
        --mpk backbone=$build/backbone/rf_detr_seg_medium_w8a16_w16a16_backbone_mpk.tar.gz \
        --mpk decoder=$build/decoder/rf_detr_seg_medium_w8a16_w16a16_decoder_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --limit 2000 \
        --output results/accuracy

--limit 2000 is the dataset's samples in model.yaml, which CI passes. It writes results/accuracy/model-report.json.

Evaluation protocol, after RF-DETR's COCO evaluation (https://github.com/roboflow/rf-detr) and the COCO detection
evaluation (https://cocodataset.org/#detection-eval):

- Split: COCO 2017 val, one image per sample, drawn by `subset.sample` when `--limit` is set.
- Transforms: decode to RGB with Pillow ignoring EXIF orientation, as the annotations do. Neat stretches each
  image to 432x432 with an antialiased bilinear filter and applies ImageNet normalization.
- Decoding: the class's `infer()` path. The CPU passes the backbone's 200 best proposals to the decoder, and
  `decode` keeps the 200 best sigmoid box-class pairs with boxes in source pixels and masks resized bilinearly to
  the source image and thresholded at logit 0.
- Metrics: COCOeval segm AP and AR at maxDets 1, 10 and 100, and bbox AP and AP50, over every sampled image,
  including images without a detection. Masks are encoded as RLE.
- Deviations: the class drops pairs scoring below 0.001 and the logit slots that are not COCO categories, which
  COCOeval would not score. Each IoU type gets results without the other's field, so COCO takes a mask's area from
  the mask rather than its box.
"""

# Copied from models/rf_detr_seg_nano/scripts/accuracy.py

from __future__ import annotations

import contextlib
import io
import multiprocessing
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import PIL
from faster_coco_eval import COCO, COCOeval_faster
from faster_coco_eval.core import mask as mask_util
from inference import RfDetrSegMedium, SegPredictions
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from utils.accuracy_helpers import (
    RunnerQueue,
    coco_results,
    coco_stats,
    log_progress,
    parse_args,
    parse_mpks,
    prefetched,
    read_rgb,
    save_report,
)

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

ANNOTATIONS = "annotations/instances_val2017.json"
IMAGES = "val2017"
MASK_CHUNK = 32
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
# Images each runner keeps in flight, as in performance.py.
QUEUE_DEPTH = 4
# Decode and encode the masks in parallel while the next images run on the board.
DECODERS = 8


def load_dataset(dataset_dir: Path, limit: int | None) -> tuple[COCO, list[int], int]:
    """Return the ground truth, the sampled image IDs, and the available count."""
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(dataset_dir / ANNOTATIONS))

    available = sorted(ground_truth.getImgIds())
    image_ids = subset.sample(available, limit)

    return ground_truth, image_ids, len(available)


def predict(model: RfDetrSegMedium, image_dir: Path, records: list[dict]) -> tuple[list[dict], float]:
    """Queue images through the class's backbone and decoder, decode them in worker processes, collect public
    predictions in dataset order and time the loop.

    Each step of infer() runs on the class's configured models, but on local queued runners, so the backbone works
    on the next images while the decoder works on the current one. Decoded results are collected in the order the
    decoder returns them. The timed loop includes image loading, runner builds, inference, decoding and worker
    startup. It excludes shutdown.
    """
    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    decoding: deque = deque()
    detections: list[dict] = []
    count = 0

    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        return read_rgb(path, record)

    def start_decoder() -> None:
        """Pass the oldest backbone result to the decoder, making room in its queue first."""
        record, sample = backbone.pull()
        inputs = model.decoder_inputs(sample.tensors)
        if decoder.full:
            start_decoding()
        decoder.push(inputs, record)

    def start_decoding() -> None:
        """Send the oldest decoder result to a worker process, and bound the results waiting for one."""
        record, sample = decoder.pull()
        # Copies, because the runner reuses its output buffers while a decoder process may still read them.
        outputs = tuple(tensor.to_numpy(copy=True) for tensor in sample.tensors)
        decoding.append(decoders.submit(decoded_detections, outputs, record, model.top_k, model.score_threshold))
        if len(decoding) >= 2 * DECODERS:
            collect_detections()

    def collect_detections() -> None:
        """Wait for the oldest worker result and keep its COCO results."""
        nonlocal count
        detections.extend(decoding.popleft().result())
        count += 1
        log_progress(count, len(records), started)

    spawn = multiprocessing.get_context("spawn")
    started = time.monotonic()
    with (
        ProcessPoolExecutor(DECODERS, mp_context=spawn) as decoders,
        RunnerQueue("backbone", model.backbone, options, model.INFERENCE_TIMEOUT_MS) as backbone,
        RunnerQueue("decoder", model.decoder, options, model.INFERENCE_TIMEOUT_MS) as decoder,
    ):
        with contextlib.closing(prefetched(load_image, records)) as images:
            for record, image in zip(records, images, strict=True):
                inputs = [model.frame_tensor(image)]
                if backbone.full:
                    start_decoder()
                backbone.push(inputs, record)

        backbone.close_input()
        while backbone.in_flight:
            start_decoder()

        decoder.close_input()
        while decoder.in_flight:
            start_decoding()

        while decoding:
            collect_detections()

        elapsed = time.monotonic() - started

    if not detections:
        raise SystemExit("the model produced no detections")

    return detections, elapsed


def decoded_detections(
    outputs: tuple[np.ndarray, np.ndarray, np.ndarray], record: dict, top_k: int, score_threshold: float
) -> list[dict]:
    """Decode one image's copied decoder outputs with RfDetrSegMedium.decode and return its COCO results.

    Runs in a decoder process, with the limits of the configured model, so infer() and this script share one decode.
    """
    dets, labels, masks = outputs
    # The MPK returns mask logits channels-last: [1, height, width, query].
    if masks.shape[:1] != (1,):
        raise ValueError(f"unexpected mask logits: {masks.shape}")

    predictions = RfDetrSegMedium.decode(
        dets,
        labels,
        masks[0],
        record["width"],
        record["height"],
        top_k=top_k,
        score_threshold=score_threshold,
    )
    return coco_detections(predictions, record["id"])


def coco_detections(predictions: SegPredictions, image_id: int) -> list[dict]:
    """Convert public SegPredictions into COCO detection and RLE mask results."""
    count = len(predictions.scores)
    if not count:
        return []

    rles = []
    # Encode masks in bounded chunks so large frames keep a small Fortran uint8 working set.
    for start in range(0, count, MASK_CHUNK):
        chunk = predictions.masks[start : start + MASK_CHUNK]
        binary = np.asfortranarray(chunk.transpose(1, 2, 0).astype(np.uint8))
        rles.extend(mask_util.encode(binary))

    return [
        {
            "image_id": image_id,
            "category_id": int(category_id),
            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
            "score": float(score),
            "segmentation": rle,
        }
        for (x1, y1, x2, y2), score, category_id, rle in zip(
            predictions.boxes, predictions.scores, predictions.category_ids, rles, strict=True
        )
    ]


def evaluate(ground_truth: COCO, detections: list[dict], image_ids: list[int]) -> tuple[dict[str, float], float]:
    """Score COCO mask and box results on all sampled images, including those with no detection."""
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

    scoring_seconds = time.monotonic() - started

    return stats, scoring_seconds


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv, __doc__)
    mpks = parse_mpks(args.mpk)

    log(f"COCO image decoding with Pillow {PIL.__version__}, NumPy {np.__version__}")

    ground_truth, image_ids, available = load_dataset(args.dataset_dir, args.limit)
    records = ground_truth.loadImgs(image_ids)

    with model_package("rf_detr_seg_medium", mpks) as model_package_dir, RfDetrSegMedium(model_package_dir) as model:
        detections, inference_seconds = predict(model, args.dataset_dir / IMAGES, records)

    stats, scoring_seconds = evaluate(ground_truth, detections, image_ids)

    details = {
        "detections": len(detections),
        "inference_seconds": round(inference_seconds, 1),
        "scoring_seconds": round(scoring_seconds, 1),
    }
    save_report(args, IMAGES, stats, len(image_ids), available, details)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
