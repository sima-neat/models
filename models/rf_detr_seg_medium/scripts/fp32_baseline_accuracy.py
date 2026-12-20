r"""Score RF-DETR Seg Medium's converted FP32 ONNX on a host, the way accuracy.py scores the MPKs.

It shares accuracy.py's COCO annotations, seeded image sample, image prefetching and COCO mask and box scoring, and
calibration.py's top-proposal selection between the backbone and the decoder. It matches RfDetrSegMedium's Pillow
bilinear 432x432 stretch and ImageNet normalization, and upstream rfdetr's PostProcess decoding: the 200 best
query/class pairs by sigmoid score, boxes scaled to the image, and mask logits resized bilinearly and thresholded at
zero. The decoding is copied here so the baseline runs without PyNeat. Only the compiled MPKs are replaced, by ONNX
Runtime on the CPU.

model.yaml has no fp32_baseline entry for this model. Without --limit the script scores all 5000 val2017 images. The
accuracy stage scores a seeded sample of 2000, the number accuracy.samples sets. Add --limit 2000 to score that same
sample.

Set dataset to the extracted coco-2017-val directory. From the repository root, with convert.py's output in
build/rf_detr_seg_medium/onnx/:

    python -m pip install --no-deps -e .
    python -m pip install \
        -r models/rf_detr_seg_medium/scripts/requirements-accuracy.txt opencv-python-headless onnxruntime
    python models/rf_detr_seg_medium/scripts/fp32_baseline_accuracy.py \
        --backbone build/rf_detr_seg_medium/onnx/backbone.onnx \
        --decoder build/rf_detr_seg_medium/onnx/decoder.onnx \
        --dataset "coco-2017-val=$dataset" --output build/rf_detr_seg_medium/fp32-baseline.json

It writes build/rf_detr_seg_medium/fp32-baseline.json.
"""

# Copied from models/rf_detr_seg_nano/scripts/fp32_baseline_accuracy.py

from __future__ import annotations

import argparse
import io
import json
import multiprocessing
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import accuracy
import cv2
import numpy as np
from calibration import IMAGE_SIZE, MEAN, QUERY_COUNT, STD, select_top_proposals
from faster_coco_eval.core import mask as mask_util
from model_report import log
from PIL import Image

CLASS_COUNT = 91
MASK_SIZE = IMAGE_SIZE // 4
# Upstream's num_select: how many query/class pairs PostProcess keeps per image.
TOP_K = 200
SCORE_THRESHOLD = 0.001
# Resizing and encoding the masks is CPU work per image; worker processes keep up with ONNX Runtime.
DECODERS = 8
# calibration.preprocess_image's per-channel arithmetic, tabulated for every uint8 value and laid out HWC.
NORMALIZE = ((np.arange(256, dtype=np.float32)[:, None] / 255.0 - MEAN.ravel()) / STD.ravel()).reshape(1, 256, 3)
# Runs one preprocessed HWC image and returns its dets, labels and mask logits in the MPKs' layout.
Inference = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


def preprocess(content: bytes) -> np.ndarray:
    """Return the same values as calibration.preprocess_image, in the backbone's HWC layout."""
    with Image.open(io.BytesIO(content)) as image:
        resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)

    return cv2.LUT(np.asarray(resized), NORMALIZE)


def decode(dets: np.ndarray, labels: np.ndarray, masks: np.ndarray, record: dict, valid: np.ndarray) -> list[dict]:
    """Return the COCO results, each with a box and an RLE mask, for the image that record describes.

    masks holds each query's mask logits as [height, width, query].
    """
    width, height = record["width"], record["height"]
    if dets.shape != (1, QUERY_COUNT, 4) or labels.shape != (1, QUERY_COUNT, CLASS_COUNT):
        raise ValueError(f"unexpected decoder outputs: dets={dets.shape}, labels={labels.shape}")

    if masks.shape != (MASK_SIZE, MASK_SIZE, QUERY_COUNT):
        raise ValueError(f"unexpected mask logits: {masks.shape}")

    if not (np.isfinite(dets).all() and np.isfinite(labels).all() and np.isfinite(masks).all()):
        raise ValueError("ONNX output contains non-finite values")

    logits = np.clip(labels[0], -80, 80)
    scores = (1.0 / (1.0 + np.exp(-logits))).ravel()
    order = np.argsort(-scores, kind="stable")[:TOP_K]
    # RF-DETR keeps the 91 original COCO slots; 11 of them are unused.
    order = order[(scores[order] >= SCORE_THRESHOLD) & valid[order % CLASS_COUNT]]
    if not order.size:
        return []

    queries = order // CLASS_COUNT
    cx, cy, w, h = dets[0, queries].T
    x1, x2 = np.clip((cx - w / 2) * width, 0, width), np.clip((cx + w / 2) * width, 0, width)
    y1, y2 = np.clip((cy - h / 2) * height, 0, height), np.clip((cy + h / 2) * height, 0, height)

    rles = []
    # Resize a few masks at a time, so a large image does not hold every kept mask at once.
    for start in range(0, queries.size, accuracy.MASK_CHUNK):
        chunk = queries[start : start + accuracy.MASK_CHUNK]
        # cv2.resize matches upstream's bilinear F.interpolate (align_corners=False) and drops a single channel.
        resized = cv2.resize(np.ascontiguousarray(masks[:, :, chunk]), (width, height), interpolation=cv2.INTER_LINEAR)
        binary = (resized.reshape(height, width, chunk.size) > 0).astype(np.uint8)
        rles.extend(mask_util.encode(np.asfortranarray(binary)))

    return [
        {
            "image_id": record["id"],
            "category_id": int(category),
            "bbox": [float(x), float(y), float(right - x), float(bottom - y)],
            "score": float(score),
            "segmentation": rle,
        }
        for x, y, right, bottom, score, category, rle in zip(
            x1, y1, x2, y2, scores[order], order % CLASS_COUNT, rles, strict=True
        )
    ]


def onnx_pipeline(backbone: Path, decoder: Path) -> Inference:
    """Return a function that runs one preprocessed image through the backbone and decoder ONNX, selecting the top
    proposals between them as calibration.py does, with outputs laid out as the MPKs'."""
    import onnxruntime as ort

    backbone_session = ort.InferenceSession(str(backbone), providers=["CPUExecutionProvider"])
    decoder_session = ort.InferenceSession(str(decoder), providers=["CPUExecutionProvider"])
    decoder_inputs = [value.name for value in decoder_session.get_inputs()]

    def infer(image):
        # preprocess returns HWC; the backbone takes NCHW, and the decoder returns masks as
        # [1, query, height, width].
        features, scores, boxes = backbone_session.run(None, {"input": image.transpose(2, 0, 1)[None]})
        proposals = select_top_proposals(scores, boxes)
        dets, labels, masks = decoder_session.run(None, dict(zip(decoder_inputs, (features, proposals), strict=True)))
        return dets, labels, masks[0].transpose(1, 2, 0)

    return infer


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", type=Path, required=True, help="the backbone.onnx convert.py publishes")
    parser.add_argument("--decoder", type=Path, required=True, help="the decoder.onnx convert.py publishes")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics")
    parser.add_argument("--limit", type=int, help="score a seeded sample of images, for a quick check")
    args = parser.parse_args(argv)

    args.dataset_dir = Path(args.dataset.split("=", 1)[1])

    return args


def predict(infer: Inference, image_dir: Path, records: list[dict], valid: np.ndarray) -> list[dict]:
    """Collect reference predictions in dataset order, decoding earlier images in worker processes."""

    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        return preprocess(path.read_bytes())

    detections: list[dict] = []
    total = len(records)

    started = time.monotonic()
    images = accuracy.prefetched(load_image, records)

    with ProcessPoolExecutor(DECODERS, mp_context=multiprocessing.get_context("spawn")) as decoders:
        pending: deque = deque()
        for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
            dets, labels, masks = infer(image)
            pending.append(decoders.submit(decode, dets, labels, masks, record, valid))
            if len(pending) > 2 * DECODERS:
                detections.extend(pending.popleft().result())

            if count == 1 or count % 250 == 0 or count == total:
                ms_per_image = (time.monotonic() - started) * 1000 / count
                log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")

        while pending:
            detections.extend(pending.popleft().result())

    if not detections:
        raise SystemExit("the model produced no detections")

    return detections


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    ground_truth, image_ids, _ = accuracy.load_dataset(args.dataset_dir, args.limit)
    infer = onnx_pipeline(args.backbone, args.decoder)
    records = ground_truth.loadImgs(image_ids)
    valid = np.isin(np.arange(CLASS_COUNT), ground_truth.getCatIds())

    detections = predict(infer, args.dataset_dir / accuracy.IMAGES, records, valid)

    # Only the metrics: a model report records the board it ran on, which a host lacks.
    stats, _ = accuracy.evaluate(ground_truth, detections, image_ids)

    args.output.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({name: round(value, 4) for name, value in stats.items()}))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
