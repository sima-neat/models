"""Provide convert.py with upstream RetinaFace loading and the comparison of the raw heads with its predictions."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
from surgery import HEAD_MODULES, STRIDES


def load_upstream(source_dir: Path) -> Any:
    """Import upstream's models/retinaface.py, and the models/net.py it imports, from the fetched file set."""
    # The file set is a content-addressed cache, so the import leaves no bytecode in it.
    write_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    sys.path.insert(0, str(source_dir))
    try:
        return importlib.import_module("models.retinaface")
    finally:
        sys.path.remove(str(source_dir))
        sys.dont_write_bytecode = write_bytecode


def join_heads(heads: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Flatten and join the raw heads as upstream's forward pass does, finest level first, into one row per anchor."""
    joined = {}
    for role, (_, values) in HEAD_MODULES.items():
        levels = [heads[f"{role}_{level}"].reshape(1, -1, values) for level in range(len(STRIDES))]
        joined[role] = np.concatenate(levels, axis=1)

    return joined


def compare_with_upstream(
    expected: dict[str, np.ndarray], heads: dict[str, np.ndarray], *, rtol: float, atol: float
) -> float:
    """Require the joined raw heads to give upstream's boxes, face probabilities and landmarks, and return the
    largest absolute difference."""
    joined = join_heads(heads)
    logits = joined["class_logit"]
    exponentials = np.exp(logits - logits.max(axis=-1, keepdims=True))
    actual = {
        "boxes": joined["bbox"],
        "scores": exponentials / exponentials.sum(axis=-1, keepdims=True),
        "landmarks": joined["landmarks"],
    }

    largest_difference = 0.0
    for name, reference in expected.items():
        value = actual[name]
        if value.shape != reference.shape or not np.isfinite(value).all():
            raise ValueError(f"Unexpected or non-finite {name}: {value.shape} vs {reference.shape}")

        np.testing.assert_allclose(value, reference, rtol=rtol, atol=atol, err_msg=name)
        largest_difference = max(largest_difference, float(np.abs(value - reference).max()))

    return largest_difference
