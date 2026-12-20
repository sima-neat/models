r"""Score the FP32 YOLO-World detector ONNX on COCO 2017 validation with Ultralytics' reference decoding.

Pass the frozen BF16 CLIP prompt archive, prompts_bf16.npz, that accuracy.py writes to its --output folder, so the
baseline isolates detector quantization. The script shares accuracy.py's COCO dataset loading, seeded image sample,
worker prefetching and COCO scoring. In place of the compiled path it uses calibration.preprocess_image, ONNX
Runtime for the detector, and the original multi-label DFL decode and class-aware NMS below instead of Neat's
BoxDecode.

model.yaml publishes the result as the reference_metrics entry with origin fp32_baseline, measured on ONNX Runtime's
CUDA provider with TF32 disabled. The commands below reproduce it on a CUDA host. --provider CUDAExecutionProvider
disables TF32. To run on the CPU, install onnxruntime in place of onnxruntime-gpu and omit --provider.

Set prompts to the prompts_bf16.npz that accuracy.py wrote and dataset to the extracted coco-2017-val directory. From
the repository root, with convert.py's output in build/yolo_world_m/onnx/:

    python -m pip install --no-deps -e .
    python -m pip install \
        -r models/yolo_world_m/scripts/requirements-accuracy.txt opencv-python-headless onnxruntime-gpu
    python models/yolo_world_m/scripts/fp32_baseline_accuracy.py \
        --onnx build/yolo_world_m/onnx/detector.onnx --prompts "$prompts" \
        --dataset "coco-2017-val=$dataset" \
        --provider CUDAExecutionProvider --output build/yolo_world_m/fp32-baseline.json

It writes build/yolo_world_m/fp32-baseline.json.
"""

# Copied from models/yolo_world_s/scripts/fp32_baseline_accuracy.py

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from accuracy import IMAGES, evaluate, load_dataset, prefetched
from calibration import IMAGE_SIZE, letterbox_geometry, preprocess_image

CLASSES = 80
STRIDES = (8, 16, 32)
# Ultralytics' COCO validation settings: keep every class score above 0.001 (several classes per box), then
# class-aware NMS at IoU 0.7 over at most 30,000 candidates, keeping at most 300 detections per image.
SCORE_THRESHOLD = 0.001
IOU_THRESHOLD = 0.7
MAX_CANDIDATES = 30_000
MAX_DETECTIONS_PER_IMAGE = 300
# Ultralytics offsets each class's boxes by this many pixels, so one NMS pass never compares two classes.
CLASS_OFFSET = 7680
# Each box edge is a distribution over REG_MAX bins. Its expected bin is the edge distance in cells.
REG_MAX = 16
# The detector returns bbox_dfl_s8/16/32 then class_prob_s8/16/32, here in NHWC. Anchors are the grid-cell centres
# of each level, row-major from stride 8 to stride 32, as Ultralytics' make_anchors lays them out.
GRIDS = [IMAGE_SIZE // stride for stride in STRIDES]
OUTPUT_SHAPES = [(1, size, size, channels) for channels in (4 * REG_MAX, CLASSES) for size in GRIDS]
ANCHORS = np.concatenate(
    [np.stack(np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5), axis=-1).reshape(-1, 2) for size in GRIDS]
)
ANCHOR_STRIDES = np.repeat(STRIDES, [size * size for size in GRIDS])[:, None]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="BF16 CLIP embeddings, mask and category IDs")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--provider",
        choices=["CPUExecutionProvider", "CUDAExecutionProvider"],
        default="CPUExecutionProvider",
    )
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be coco-2017-val=<extracted directory>")

    dataset_id, directory = args.dataset.split("=", 1)
    if dataset_id != "coco-2017-val":
        parser.error("expected coco-2017-val")

    args.dataset_dir = Path(directory)

    return args


def load_prompts(path: Path, categories: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as archive:
        embeddings = archive["text_embeddings"].copy()
        mask = archive["prompt_mask"].copy()
        np.testing.assert_array_equal(archive["category_ids"], categories)

    return embeddings, mask


def create_session(onnx_path: Path, provider_name: str) -> Any:
    if provider_name == "CUDAExecutionProvider":
        # Reuse the CUDA/cuDNN libraries already installed with PyTorch.
        import torch  # noqa: F401

        ort.preload_dlls()

    if provider_name not in ort.get_available_providers():
        raise RuntimeError(f"requested provider {provider_name} unavailable")

    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 4
    provider = (provider_name, {"use_tf32": "0"}) if provider_name == "CUDAExecutionProvider" else provider_name

    return ort.InferenceSession(str(onnx_path), settings, providers=[provider])


def image_boxes(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Map x1, y1, x2, y2 boxes from the letterboxed input onto the original image and clip them to it."""
    gain, _, (left, top, _, _) = letterbox_geometry(width, height)
    mapped = (np.asarray(boxes, dtype=np.float64) - [left, top, left, top]) / gain
    mapped[:, 0::2] = mapped[:, 0::2].clip(0, width)
    mapped[:, 1::2] = mapped[:, 1::2].clip(0, height)

    return mapped


def edge_distances(distributions: np.ndarray) -> np.ndarray:
    """Return the left, top, right and bottom distances in cells: the expected bin of each edge's softmax."""
    logits = distributions.reshape(-1, 4, REG_MAX).astype(np.float64)
    weights = np.exp(logits - logits.max(axis=2, keepdims=True))

    return (weights / weights.sum(axis=2, keepdims=True)) @ np.arange(REG_MAX, dtype=np.float64)


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one x1, y1, x2, y2 box with each of boxes."""
    width = (np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])).clip(0)
    height = (np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])).clip(0)
    overlap = width * height

    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    return overlap / (area + areas - overlap + 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Greedy NMS like torchvision: indices of the kept boxes, best first, dropping overlaps above IOU_THRESHOLD."""
    order = np.argsort(-scores, kind="stable")
    kept = []
    while len(order) and len(kept) < MAX_DETECTIONS_PER_IMAGE:
        best, order = order[0], order[1:]
        kept.append(best)
        order = order[iou(boxes[best], boxes[order]) <= IOU_THRESHOLD]

    return np.array(kept, dtype=np.int64)


def decode(outputs: Sequence[np.ndarray], image_id: int, width: int, height: int, categories: np.ndarray) -> np.ndarray:
    """Return COCO result rows [image_id, x, y, w, h, score, category_id] for one image.

    Selects detections as Ultralytics' COCO validation does: every anchor/class pair scoring above SCORE_THRESHOLD,
    the MAX_CANDIDATES best of them, then class-aware NMS keeping at most MAX_DETECTIONS_PER_IMAGE.
    """
    shapes = [output.shape for output in outputs]
    if shapes != OUTPUT_SHAPES:
        raise ValueError(f"unexpected detector outputs: {shapes}")

    distributions = np.concatenate([output.reshape(-1, 4 * REG_MAX) for output in outputs[:3]])
    probabilities = np.concatenate([output.reshape(-1, CLASSES) for output in outputs[3:]])
    if not (np.isfinite(distributions).all() and np.isfinite(probabilities).all()):
        raise ValueError("detector output contains non-finite values")

    if probabilities.min() < -0.01 or probabilities.max() > 1.01:
        raise ValueError("expected sigmoid class probabilities, not logits")

    anchor, label = np.nonzero(probabilities > SCORE_THRESHOLD)
    scores = probabilities[anchor, label]
    if len(scores) > MAX_CANDIDATES:
        best = np.argsort(-scores, kind="stable")[:MAX_CANDIDATES]
        anchor, label, scores = anchor[best], label[best], scores[best]

    if not len(scores):
        return np.zeros((0, 7))

    # Decode each distinct candidate anchor once. Several classes can share it.
    unique, inverse = np.unique(anchor, return_inverse=True)
    distances = edge_distances(distributions[unique])[inverse]
    corners = np.hstack([ANCHORS[anchor] - distances[:, :2], ANCHORS[anchor] + distances[:, 2:]])
    corners *= ANCHOR_STRIDES[anchor]

    kept = nms(corners + (label * CLASS_OFFSET)[:, None], scores)
    x1, y1, x2, y2 = image_boxes(corners[kept], width, height).T
    ids = np.full(kept.shape, image_id)

    return np.stack([ids, x1, y1, x2 - x1, y2 - y1, scores[kept], categories[label[kept]]], axis=1)


def predict(
    session: Any,
    embeddings: np.ndarray,
    mask: np.ndarray,
    image_dir: Path,
    records: list[dict],
    categories: np.ndarray,
) -> np.ndarray:
    """Collect reference detections in dataset order with Ultralytics preprocessing and decoding."""

    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        return preprocess_image(path.read_bytes())

    rows = []
    total = len(records)

    started = time.monotonic()
    with contextlib.closing(prefetched(load_image, records)) as images:
        for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
            inputs = {"images": image.transpose(2, 0, 1)[None], "text_embeddings": embeddings, "prompt_mask": mask}
            outputs = [value.transpose(0, 2, 3, 1) for value in session.run(None, inputs)]
            rows.append(decode(outputs, record["id"], record["width"], record["height"], categories))

            if count == 1 or count % 250 == 0 or count == total:
                seconds_per_image = (time.monotonic() - started) / count
                print(f"{count}/{total}, {seconds_per_image:.3f} s/image", flush=True)

    if not any(len(row) for row in rows):
        raise SystemExit("the model produced no detections")

    return np.concatenate(rows)


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    ground_truth, image_ids, available, _, categories = load_dataset(args.dataset_dir, args.limit)
    embeddings, mask = load_prompts(args.prompts, categories)
    session = create_session(args.onnx, args.provider)

    started = time.monotonic()
    records = ground_truth.loadImgs(image_ids)
    detections = predict(session, embeddings, mask, args.dataset_dir / IMAGES, records, categories)
    stats, _ = evaluate(ground_truth, detections, image_ids)
    elapsed_seconds = time.monotonic() - started

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "evaluated_samples": len(records),
        "available_samples": available,
        "metrics": stats,
        "seconds": elapsed_seconds,
        "onnx_sha256": file_sha256(args.onnx),
        "prompts_sha256": file_sha256(args.prompts),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
