"""Score an image-text model's FP32 encoders on the host as its accuracy.py scores the MPKs on a DevKit.

Each model's baseline_accuracy.py keeps its own image selection, preprocessing and class embeddings, and passes the
unit-length image embeddings here. This module ranks the classes as accuracy.py does: cosine similarity with every
class embedding, top-1 and top-5, ties broken by the lower class index.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from . import log


def zero_shot_accuracy(
    class_embeddings: np.ndarray, names: Sequence[str], labels: dict[str, int], embeddings: Iterable[np.ndarray]
) -> dict[str, float]:
    """Rank the classes for each unit-length image embedding in selection order and return top-1 and top-5."""
    top1 = 0
    top5 = 0
    total = len(names)
    if not total:
        raise ValueError("no validation images to score")

    for count, (name, embedding) in enumerate(zip(names, embeddings, strict=True), start=1):
        ranked = np.argsort(-(class_embeddings @ embedding), kind="stable")[:5]
        label = labels[name]
        top1 += int(ranked[0] == label)
        top5 += int(label in ranked)

        if count == 1 or count % 1000 == 0 or count == total:
            log(f"{count}/{total} images")

    return {"top1_accuracy": top1 / total, "top5_accuracy": top5 / total}
