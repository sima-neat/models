"""Score a DETR-family model's converted FP32 graphs on COCO val2017 through its own host steps.

RF-DETR, RF-DETR Seg and DETR ResNet share COCO's image draw and scorer with their accuracy.py and differ in how
their inference class prepares an image, selects proposals and decodes. Each model's baseline_accuracy.py passes its
own accuracy.py, calibration.py, surgery.py and inference class, so ONNX Runtime replaces the MPKs, and a host
equivalent replaces each step Neat runs natively.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import multiprocessing
from collections import deque
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from . import log, onnx_baseline


def rf_detr_main(
    script: str,
    doc: str,
    argv: list[str] | None,
    model: Any,
    accuracy: ModuleType,
    calibration: ModuleType,
    surgery: ModuleType,
) -> int:
    """Run the backbone, the class's proposal selection, the decoder and the class's box decoding."""
    args, ground_truth, image_ids, available, records = load(script, doc, argv, accuracy)
    graphs = open_sessions(args.model_dir, "backbone.onnx", "decoder.onnx")
    backbone, decoder = graphs.values()
    settings = model_settings(model)
    rows = []

    def prepare(image: np.ndarray) -> np.ndarray:
        return stretch(image, surgery.IMAGE_SIZE, surgery.IMAGE_SIZE, calibration.MEAN, calibration.STD)

    def detect(record: dict, image: np.ndarray) -> None:
        dets, labels = run_rf_detr(backbone, decoder, model, surgery, image)
        found = model.decode_boxes(dets, labels, record["width"], record["height"], **settings)
        rows.append(accuracy.coco_rows(found, record["id"]))

    predict(accuracy, args.dataset_dir, records, prepare, detect)

    conditions = (
        f"{surgery.IMAGE_SIZE}x{surgery.IMAGE_SIZE} stretch, ImageNet normalization, {model.QUERY_COUNT} proposals, "
        f"top {model.RANKED_PAIRS} box-class pairs, threshold {settings['score_threshold']}"
    )
    detections = np.concatenate(rows) if rows else []
    finish(args, accuracy, ground_truth, image_ids, available, detections, graphs, conditions)

    return 0


def rf_detr_seg_main(
    script: str, doc: str, argv: list[str] | None, model: Any, accuracy: ModuleType, surgery: ModuleType
) -> int:
    """Run the class's image preparation, the backbone, its proposal selection, the decoder and its mask decoding."""
    args, ground_truth, image_ids, available, records = load(script, doc, argv, accuracy)
    graphs = open_sessions(args.model_dir, "backbone.onnx", "decoder.onnx")
    backbone, decoder = graphs.values()
    settings = model_settings(model)
    detections: list[dict] = []
    decoding: deque = deque()

    with ProcessPoolExecutor(accuracy.DECODERS, mp_context=multiprocessing.get_context("spawn")) as decoders:

        def detect(record: dict, image: np.ndarray) -> None:
            batch = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
            dets, labels, masks = run_rf_detr(backbone, decoder, model, surgery, batch)
            # decode reads the mask logits channels-last, as the MPK returns them.
            outputs = (dets, labels, masks[0].transpose(1, 2, 0))
            decoding.append(decoders.submit(segments, model, accuracy.coco_detections, outputs, record, settings))
            if len(decoding) >= 2 * accuracy.DECODERS:
                detections.extend(decoding.popleft().result())

        predict(accuracy, args.dataset_dir, records, model.prepare_image, detect)
        while decoding:
            detections.extend(decoding.popleft().result())

    conditions = (
        f"{model.IMAGE_SIZE}x{model.IMAGE_SIZE} Pillow bilinear stretch, ImageNet normalization, "
        f"{model.QUERY_COUNT} proposals, top {model.RANKED_PAIRS} box-class pairs, "
        f"threshold {settings['score_threshold']}, masks resized bilinearly and cut at logit 0"
    )
    finish(args, accuracy, ground_truth, image_ids, available, detections, graphs, conditions)

    return 0


def detr_main(
    script: str,
    doc: str,
    argv: list[str] | None,
    model: Any,
    accuracy: ModuleType,
    calibration: ModuleType,
    surgery: ModuleType,
) -> int:
    """Run DETR with the public recipe’s class selection and box mapping."""
    args, ground_truth, image_ids, available, records = load(script, doc, argv, accuracy)
    graphs = open_sessions(args.model_dir, "model.onnx")
    (session,) = graphs.values()
    settings = model_settings(model)
    width, height = surgery.INPUT_WIDTH, surgery.INPUT_HEIGHT
    rows = []

    def prepare(image: np.ndarray) -> np.ndarray:
        return stretch(image, width, height, calibration.MEAN, calibration.STD)

    def detect(record: dict, image: np.ndarray) -> None:
        logits, box_logits = onnx_baseline.run_heads(session, surgery, image)
        found = detr_decode(logits, box_logits, (record["width"], record["height"]), **settings)
        # As the class's detections() does, drop the unused COCO category slots.
        rows.append(accuracy.coco_rows(found[~np.isin(found[:, 5], model.UNUSED_CATEGORIES)], record["id"]))

    predict(accuracy, args.dataset_dir, records, prepare, detect)

    conditions = (
        f"{width}x{height} stretch, ImageNet normalization, host DETR decode: softmax with no-object class, "
        f"top {settings['top_k']} queries, threshold {settings['score_threshold']}, whole-pixel boxes"
    )
    detections = np.concatenate(rows) if rows else []
    finish(args, accuracy, ground_truth, image_ids, available, detections, graphs, conditions)

    return 0


def load(
    script: str, doc: str, argv: list[str] | None, accuracy: ModuleType
) -> tuple[argparse.Namespace, Any, list[int], int, list[dict]]:
    """Parse the baseline arguments and load accuracy.py's COCO draw, or its first image to validate."""
    args = onnx_baseline.parse_args(script, doc, argv)
    ground_truth, image_ids, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    return args, ground_truth, image_ids, available, records


def open_sessions(model_dir: Path, *names: str) -> dict[Path, ort.InferenceSession]:
    return {model_dir / name: onnx_baseline.open_session(model_dir / name) for name in names}


def run_rf_detr(
    backbone: ort.InferenceSession, decoder: ort.InferenceSession, model: Any, surgery: ModuleType, batch: np.ndarray
) -> list[np.ndarray]:
    """Run the backbone, the class's top-proposal selection and the decoder on one NCHW image."""
    features, scores, boxes = backbone.run([surgery.FEATURES, surgery.SCORES, surgery.BOXES], {surgery.INPUT: batch})
    proposals = model.select_top_proposals(scores, boxes)

    return decoder.run(surgery.OUTPUTS, {surgery.FEATURES: features, surgery.PROPOSALS: proposals})


def model_settings(model: Any) -> dict[str, Any]:
    """The detection limit and score threshold the class defaults to, as accuracy.py constructs it."""
    parameters = inspect.signature(model).parameters

    return {name: parameters[name].default for name in ("top_k", "score_threshold")}


def stretch(image: np.ndarray, width: int, height: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Stretch RGB pixels to the normalized NCHW input; OpenCV's bilinear resize stands in for Neat's."""
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    pixels = resized.astype(np.float32) / 255.0
    normalized = (pixels - np.ravel(mean)) / np.ravel(std)

    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])


def predict(
    accuracy: ModuleType,
    dataset_dir: Path,
    records: list[dict],
    prepare: Callable[[np.ndarray], np.ndarray],
    detect: Callable[[dict, np.ndarray], None],
) -> None:
    """Prepare accuracy.py's RGB images ahead on its worker threads and detect them in selection order."""
    image_dir = dataset_dir / accuracy.IMAGES

    def load_image(record: dict) -> np.ndarray:
        return prepare(accuracy.read_rgb(image_dir / record["file_name"], record))

    total = len(records)
    with contextlib.closing(accuracy.prefetched(load_image, records)) as images:
        for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
            detect(record, image)

            if count == 1 or count % 250 == 0 or count == total:
                log(f"{count}/{total} images")


def segments(
    model: Any,
    coco_detections: Callable,
    outputs: tuple[np.ndarray, np.ndarray, np.ndarray],
    record: dict,
    settings: dict[str, Any],
) -> list[dict]:
    """Decode one image's boxes and masks with the class and convert them to COCO results, in a worker process."""
    predictions = model.decode(*outputs, record["width"], record["height"], **settings)

    return coco_detections(predictions, record["id"])


def detr_decode(
    logits: np.ndarray,
    box_logits: np.ndarray,
    image_size: tuple[int, int],
    *,
    top_k: int,
    score_threshold: float,
) -> np.ndarray:
    """Rank one foreground class per query and map its normalized box onto the original image."""
    if not (np.isfinite(logits).all() and np.isfinite(box_logits).all()):
        raise ValueError("DETR returned non-finite logits")

    # The last class participates in the softmax but represents no object.
    probabilities = np.exp(logits[0] - logits[0].max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    labels = probabilities[:, :-1].argmax(axis=1)
    scores = probabilities[np.arange(len(labels)), labels]
    selected = np.argsort(-scores, kind="stable")[:top_k]
    selected = selected[scores[selected] >= score_threshold]

    # Scale the center and size directly, since both axes are stretched independently.
    boxes = 1 / (1 + np.exp(-box_logits[0, selected]))
    center, size = np.split(boxes, 2, axis=1)
    start = np.clip(center - size / 2, 0, 1) * image_size
    end = np.clip(center + size / 2, 0, 1) * image_size
    origin = np.floor(start + 0.5)
    extent = np.floor(end - start + 0.5)
    return np.column_stack((origin, origin + extent, scores[selected], labels[selected])).astype(np.float32)


def finish(
    args: argparse.Namespace,
    accuracy: ModuleType,
    ground_truth: Any,
    image_ids: list[int],
    available: int,
    detections: np.ndarray | list[dict],
    graphs: dict[Path, ort.InferenceSession],
    conditions: str,
) -> None:
    """Score the draw with accuracy.py's COCO scorer and save its reference, unless only validating."""
    if args.validate_only:
        return

    if not len(detections):
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    onnx_baseline.save(args, graphs, image_ids, available, metrics, conditions)
