"""Provide compile.py with the output pairs and landmark scores that numerical fidelity compares."""

from __future__ import annotations

import numpy as np
from surgery import OUTPUTS

# Identity holds 39 records of 5 values, and records 0 to 32 are the landmarks.
RECORD_VALUES = 5
LANDMARKS = 33


def pair_outputs(
    expected: list[np.ndarray], actual: list[np.ndarray], score_channels: dict[str, int]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Pair one sample's converted ONNX outputs with the quantized graph's, and their landmark scores, by name."""
    if [output.size for output in actual] != [output.size for output in expected]:
        raise RuntimeError(f"quantized outputs {[output.shape for output in actual]} do not follow {OUTPUTS}")
    pairs = {
        name: (value, output.reshape(value.shape))
        for name, value, output in zip(OUTPUTS, expected, actual, strict=True)
    }
    reference, quantized = (landmark_scores(value, score_channels) for value in pairs["Identity"])
    return pairs | {name: (reference[name], quantized[name]) for name in score_channels}


def landmark_scores(identity: np.ndarray, score_channels: dict[str, int]) -> dict[str, np.ndarray]:
    """The sigmoid of each landmark's logit in the named channels of an Identity output."""
    records = identity.reshape(-1, RECORD_VALUES)[:LANDMARKS].astype(np.float64)
    # tanh, because exp overflows on a large negative logit.
    return {name: 0.5 * (1 + np.tanh(records[:, channel] / 2)) for name, channel in score_channels.items()}
