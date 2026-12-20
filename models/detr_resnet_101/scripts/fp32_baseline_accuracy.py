r"""Score DETR ResNet-101's converted FP32 ONNX on a host with accuracy.py's COCO images and scoring.

The host reference uses different preprocessing and decoding. model.yaml publishes it as the
reference_metrics entry with origin fp32_baseline, scored on all 5000 val2017 images, which is what the script
scores without --limit.

It shares accuracy.py's COCO annotations, seeded image sample and COCO scoring. In place of the compiled path's Neat
preprocessing and native DETR box decoder, it uses the steps the published baseline used: Pillow stretches each
image to 640x640 as calibration.stretch does, and the CPU normalizes it with ImageNet statistics. ONNX Runtime runs
the graph, and the CPU applies a sigmoid to the box logits and a softmax to the class logits. Each of the 100
queries becomes one detection: its most probable class other than "no object", with its box mapped back to the
image.

Set dataset to the extracted coco-2017-val directory. From the repository root, with convert.py's output in
build/detr_resnet_101/onnx/:

    python -m pip install --no-deps -e .
    python -m pip install \
        -r models/detr_resnet_101/scripts/requirements-accuracy.txt opencv-python-headless onnxruntime
    python models/detr_resnet_101/scripts/fp32_baseline_accuracy.py \
        --onnx build/detr_resnet_101/onnx/model.onnx --dataset "coco-2017-val=$dataset" \
        --output build/detr_resnet_101/fp32-baseline.json

It writes build/detr_resnet_101/fp32-baseline.json.
"""

# Copied from models/detr_resnet_50/scripts/fp32_baseline_accuracy.py

from __future__ import annotations

import argparse
import io
import json
import time
from collections.abc import Callable
from pathlib import Path

import accuracy
import cv2
import numpy as np
import onnxruntime
from calibration import MEAN, STD, stretch
from model_report import log
from PIL import Image

QUERY_COUNT = 100
# DETR keeps the 91 original COCO category slots, so a class index is its COCO category ID.
# The last class means "no object".
CLASSES = 92
# Runs one preprocessed HWC image and returns its (logits, pred_boxes).
Inference = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
# calibration.preprocess_image's per-channel arithmetic, tabulated for every uint8 value and laid out HWC.
NORMALIZE = ((np.arange(256, dtype=np.float32)[:, None] / 255.0 - MEAN) / STD).reshape(1, 256, 3)


def preprocess(content: bytes) -> np.ndarray:
    """Return the same values as calibration.preprocess_image, in HWC layout."""
    with Image.open(io.BytesIO(content)) as image:
        stretched = stretch(image.convert("RGB"))

    return cv2.LUT(np.asarray(stretched), NORMALIZE)


def decode(logits: np.ndarray, boxes: np.ndarray, image_id: int, width: int, height: int) -> np.ndarray:
    """Return COCO result rows [image_id, x, y, w, h, score, category_id], one per query."""
    if logits.shape != (1, QUERY_COUNT, CLASSES) or boxes.shape != (1, QUERY_COUNT, 4):
        raise ValueError(f"unexpected model outputs: logits={logits.shape}, boxes={boxes.shape}")

    if not (np.isfinite(logits).all() and np.isfinite(boxes).all()):
        raise ValueError("model output contains non-finite values")

    shifted = np.exp(logits[0] - logits[0].max(axis=1, keepdims=True))
    probabilities = shifted / shifted.sum(axis=1, keepdims=True)
    categories = probabilities[:, :-1].argmax(axis=1)
    scores = probabilities[np.arange(QUERY_COUNT), categories]

    # Boxes are (center x, center y, width, height) as fractions of the stretched input, so the same fractions
    # of the image give image pixels.
    cx, cy, w, h = boxes[0].T
    ids = np.full(QUERY_COUNT, image_id)

    left = (cx - w / 2) * width
    top = (cy - h / 2) * height
    box_width = w * width
    box_height = h * height

    return np.stack([ids, left, top, box_width, box_height, scores, categories], axis=1)


def onnx_inference(onnx: Path) -> Inference:
    """Run the converted ONNX on the CPU; it reads the NCHW layout of the HWC image and returns the box logits
    after the sigmoid Neat's DETR decoder applies on the board."""
    session = onnxruntime.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    (input_name,) = [value.name for value in session.get_inputs()]

    def infer(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, box_logits = session.run(["logits", "box_logits"], {input_name: image.transpose(2, 0, 1)[None]})
        return logits, 1 / (1 + np.exp(-box_logits))

    return infer


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True, help="the converted model.onnx")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics")
    parser.add_argument("--limit", type=int, help="score a seeded sample of images, for a quick check")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if not args.dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")
    args.dataset_dir = Path(dataset_dir)

    return args


def predict(infer: Inference, image_dir: Path, records: list[dict]) -> np.ndarray:
    """Collect reference predictions in dataset order."""

    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        return preprocess(path.read_bytes())

    rows = []
    total = len(records)

    started = time.monotonic()
    images = accuracy.prefetched(load_image, records)

    for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
        logits, boxes = infer(image)
        detections = decode(logits, boxes, record["id"], record["width"], record["height"])
        rows.append(detections)

        if count == 1 or count % 250 == 0 or count == total:
            ms_per_image = (time.monotonic() - started) * 1000 / count
            log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")

    return np.concatenate(rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    ground_truth, image_ids, _ = accuracy.load_dataset(args.dataset_dir, args.limit)
    infer = onnx_inference(args.onnx)
    records = ground_truth.loadImgs(image_ids)

    detections = predict(infer, args.dataset_dir / accuracy.IMAGES, records)

    stats, _ = accuracy.evaluate(ground_truth, detections, image_ids)

    rounded = {name: round(value, 4) for name, value in stats.items()}
    output = {"dataset": args.dataset_id, "images": len(records), "metrics": rounded}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rounded))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
