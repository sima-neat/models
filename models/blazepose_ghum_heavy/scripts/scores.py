"""Decode BlazePose scores in conversion, numerical fidelity and COCO evaluation."""

import numpy as np


def sigmoid(logits: np.ndarray) -> np.ndarray:
    # Bound the exponent so a large negative logit cannot overflow float32.
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))


def pose_probability(logit: np.ndarray) -> np.ndarray:
    """Keep distinct pose scores for ranking even when the model runs in BF16."""
    return sigmoid(np.asarray(logit, dtype=np.float32))
