"""Score a YOLO detector's FP32 graph on COCO val2017 as the model's accuracy.py scores its MPK.

The model's baseline_accuracy.py passes its preprocessing and a detect function built on boxdecode.py. This module
runs them over the selected images and holds YOLO-World's prompt encoding and box mapping, which are not Neat's.
"""

from __future__ import annotations

import argparse
import contextlib
import io
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnxruntime as ort
from PIL import Image

from . import log, onnx_baseline


def undo_letterbox(boxes: np.ndarray, geometry: tuple, width: int, height: int) -> np.ndarray:
    """Map YOLO-World rows to the original image as its inference.py does, clipped to it and not rounded.

    geometry is calibration.letterbox_geometry(width, height), whose resized size and padding differ from Neat's.
    """
    gain, _, (left, top, _, _) = geometry
    restored = boxes.copy()
    restored[:, :4] = (boxes[:, :4] - [left, top, left, top]) / gain
    restored[:, 0:4:2] = restored[:, 0:4:2].clip(0, width)
    restored[:, 1:4:2] = restored[:, 1:4:2].clip(0, height)

    return restored


def encode_prompts(
    session: ort.InferenceSession, lookup: np.ndarray, selectors: np.ndarray, slots: int
) -> dict[str, np.ndarray]:
    """Encode YOLO-World prompts one per slot, from calibration.tokenize's token vectors and end-of-text selectors.

    Returns the detector's text_embeddings [1, slots, 512] of unit CLIP vectors and prompt_mask [1, slots].
    """
    vectors = np.zeros((1, slots, 512), np.float32)
    mask = np.zeros((1, slots), np.float32)
    for slot, (tokens, selector) in enumerate(zip(lookup, selectors, strict=True)):
        # The graph takes NCHW: [1, 512, 1, 77] token vectors and a [1, 1, 1, 96] end-of-text selector.
        inputs = {
            "token_embeddings": np.ascontiguousarray(tokens.transpose(2, 0, 1)[None]),
            "eos_selector": np.ascontiguousarray(selector.transpose(0, 2, 1)[None]),
        }
        (vector,) = session.run(None, inputs)
        vector = vector.reshape(512)

        norm = np.linalg.norm(vector)
        if not np.isfinite(vector).all() or abs(norm - 1) > 0.02:
            raise RuntimeError(f"invalid CLIP result for prompt slot {slot}")

        vectors[0, slot] = vector / norm
        mask[0, slot] = 1

    return {"text_embeddings": vectors, "prompt_mask": mask}


def score(
    args: argparse.Namespace,
    accuracy: ModuleType,
    dataset: tuple,
    graphs: dict[Path, ort.InferenceSession],
    preprocess: Callable[[bytes], np.ndarray],
    detect: Callable[[np.ndarray, int, int], np.ndarray],
    conditions: str,
) -> int:
    """Run detect on each selected image and save accuracy.py's COCO scores with onnx_baseline.save.

    preprocess turns an encoded image into the HWC float32 model input. detect takes it as an NCHW batch with the
    image's width and height and returns original-image [x1, y1, x2, y2, score, class] rows.
    """
    ground_truth, image_ids, available, categories = dataset
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)
    image_dir = args.dataset_dir / accuracy.IMAGES

    def load_image(record: dict) -> np.ndarray:
        path = image_dir / record["file_name"]
        content = path.read_bytes()

        # detect maps boxes with the annotated size, so a different file would score shifted boxes.
        annotated = (record["width"], record["height"])
        with Image.open(io.BytesIO(content)) as header:
            if header.size != annotated:
                raise ValueError(f"{path}: expected COCO image size {annotated}, got {header.size}")

        image = preprocess(content)
        return np.ascontiguousarray(image.transpose(2, 0, 1)[None])

    rows = []
    total = len(records)
    with contextlib.closing(accuracy.prefetched(load_image, records)) as images:
        for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
            boxes = detect(image, record["width"], record["height"])
            rows.append(accuracy.coco_rows(boxes, record["id"], categories))

            if count == 1 or count % 250 == 0 or count == total:
                log(f"{count}/{total} images")

    if args.validate_only:
        return 0

    detections = np.concatenate(rows)
    if not len(detections):
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    onnx_baseline.save(args, graphs, image_ids, available, metrics, conditions)

    return 0
