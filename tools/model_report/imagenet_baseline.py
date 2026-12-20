"""Score an ImageNet classifier's FP32 graph on the host as its accuracy.py scores the MPK on a DevKit.

Each model's baseline_accuracy.py keeps its own image selection and preprocessing, and passes the preprocessed HWC
images here. This module moves them to the graph's NCHW layout and ranks the logits as accuracy.py does: top-1 and
top-5 over the raw logits, ties broken by the lower class index.
"""

from __future__ import annotations

import argparse
import contextlib
from collections.abc import Callable, Iterable, Sequence
from types import ModuleType

import numpy as np
import onnxruntime as ort

from . import log, onnx_baseline

INPUT = "pixel_values"
OUTPUT = "logits"
CLASSES = 1000


def predict(
    session: ort.InferenceSession, names: Sequence[str], labels: dict[str, int], images: Iterable[np.ndarray]
) -> dict[str, float]:
    """Classify the preprocessed HWC images in selection order and return top-1 and top-5 accuracy."""
    top1 = 0
    top5 = 0
    total = len(names)
    if not total:
        raise ValueError("no validation images to score")

    for count, (name, image) in enumerate(zip(names, images, strict=True), start=1):
        pixels = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
        (logits,) = session.run([OUTPUT], {INPUT: pixels})
        if logits.dtype != np.float32 or logits.shape != (1, CLASSES) or not np.isfinite(logits).all():
            raise ValueError(f"expected {CLASSES} finite FP32 logits for one image")
        ranked = np.argsort(-logits.reshape(-1), kind="stable")[:5]
        label = labels[name]
        top1 += int(ranked[0] == label)
        top5 += int(label in ranked)

        if count == 1 or count % 1000 == 0 or count == total:
            log(f"{count}/{total} images")

    return {"top1_accuracy": top1 / total, "top5_accuracy": top5 / total}


def score(
    args: argparse.Namespace, accuracy: ModuleType, preprocess_image: Callable[[bytes], np.ndarray], conditions: str
) -> None:
    """Select and preprocess images with the model's own recipe before ranking its FP32 predictions."""
    labels, names, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    selected = names[:1] if args.validate_only else names

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    def load_image(name: str) -> np.ndarray:
        return preprocess_image((args.dataset_dir / name).read_bytes())

    with contextlib.closing(accuracy.prefetched(load_image, selected)) as images:
        metrics = predict(session, selected, labels, images)

    if not args.validate_only:
        onnx_baseline.save(args, {graph: session}, names, available, metrics, conditions)
