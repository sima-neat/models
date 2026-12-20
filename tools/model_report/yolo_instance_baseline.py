"""Score a YOLO segmentation or pose model's converted FP32 heads on COCO val2017 with ONNX Runtime.

A model's baseline_accuracy.py passes its own accuracy, calibration and surgery modules and its inference.py class,
so the image selection, RGB reader, letterbox, decoder, COCO results and scorer are the ones its MPK is measured with.
ONNX Runtime runs the graph instead of the MPK, and its NCHW heads are transposed to the MPK's NHWC layout.
"""

from __future__ import annotations

import contextlib
import io
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnxruntime as ort
from faster_coco_eval import COCO
from model_inputs import subset

from . import log, onnx_baseline


def segmentation(
    script: str,
    description: str,
    argv: list[str] | None,
    *,
    accuracy: ModuleType,
    calibration: ModuleType,
    surgery: ModuleType,
    model: type,
    conditions: str,
) -> int:
    """Score masks and boxes from one result set with accuracy.py's dataset loader, COCO results and evaluate()."""
    args = onnx_baseline.parse_args(script, description, argv)

    ground_truth, image_ids, available, categories = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    def results(outputs: list[np.ndarray], record: dict) -> list[dict]:
        return accuracy.coco_results(outputs, record, categories)

    prepare = model.prepare_image
    detections = predict(session, args.dataset_dir, records, accuracy, calibration, surgery, prepare, results)

    if args.validate_only:
        return 0

    if not detections:
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    onnx_baseline.save(args, {graph: session}, image_ids, available, metrics, conditions)

    return 0


def pose(
    script: str,
    description: str,
    argv: list[str] | None,
    *,
    accuracy: ModuleType,
    calibration: ModuleType,
    surgery: ModuleType,
    model: type,
    conditions: str,
) -> int:
    """Score keypoints and person boxes on the images with labelled keypoints, as accuracy.py does."""
    args = onnx_baseline.parse_args(script, description, argv)

    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(args.dataset_dir / accuracy.ANNOTATIONS))
    available = accuracy.scored_image_ids(ground_truth)
    image_ids = subset.sample(available, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)
    categories = ground_truth.getCatIds()
    if len(categories) != 1:
        raise SystemExit(f"expected the single COCO person category, found {categories}")

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    def prepare(image: np.ndarray) -> np.ndarray:
        # The model's input_tensor() letterboxes with a copy of this function and scales the same way.
        return calibration.letterbox(image).astype(np.float32) / np.float32(255)

    def results(outputs: list[np.ndarray], record: dict) -> list[dict]:
        people = model.decode(outputs, record["width"], record["height"])
        return accuracy.coco_results(people, record["id"], categories[0])

    detections = predict(session, args.dataset_dir, records, accuracy, calibration, surgery, prepare, results)

    if args.validate_only:
        return 0

    if not detections:
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    with contextlib.redirect_stdout(io.StringIO()):
        scored = ground_truth.loadRes(detections)
    stats = accuracy.score(ground_truth, scored, "keypoints", image_ids)
    stats |= accuracy.score(ground_truth, scored, "bbox", image_ids)
    metrics = {name: stats[name] for name in accuracy.METRICS}
    onnx_baseline.save(args, {graph: session}, image_ids, len(available), metrics, conditions)

    return 0


def predict(
    session: ort.InferenceSession,
    dataset_dir: Path,
    records: list[dict],
    accuracy: ModuleType,
    calibration: ModuleType,
    surgery: ModuleType,
    prepare: Callable[[np.ndarray], np.ndarray],
    results: Callable[[list[np.ndarray], dict], list[dict]],
) -> list[dict]:
    """Run each selected image in selection order and return the COCO results of its NHWC heads."""
    image_dir = dataset_dir / accuracy.IMAGES

    def load_image(record: dict) -> np.ndarray:
        image = calibration.decode_image((image_dir / record["file_name"]).read_bytes())
        annotated = (record["height"], record["width"])
        if image.shape[:2] != annotated:
            raise ValueError(f"{record['file_name']} decodes to {image.shape[:2]}, annotated as {annotated}")

        return np.ascontiguousarray(prepare(image).transpose(2, 0, 1)[None])

    detections = []
    total = len(records)
    with contextlib.closing(accuracy.prefetched(load_image, records)) as images:
        for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
            heads = onnx_baseline.run_heads(session, surgery, image)
            outputs = [np.ascontiguousarray(head.transpose(0, 2, 3, 1)) for head in heads]
            detections.extend(results(outputs, record))

            if count == 1 or count % 250 == 0 or count == total:
                log(f"{count}/{total} images")

    return detections
