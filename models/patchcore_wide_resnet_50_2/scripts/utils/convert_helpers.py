"""Checkpoint config check and reference comparison for PatchCore Wide ResNet-50-2's convert.py."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
from model_utils.onnx_graph import open_session, synthetic_input
from surgery import INPUT, INTERFACE, OUTPUTS


def validate_config(directory: Path, architecture: str, class_count: int, weights_tag: str) -> None:
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    declared = (config.get("architecture"), config.get("num_classes"), config.get("pretrained_cfg", {}).get("tag"))
    if declared != (architecture, class_count, weights_tag):
        raise ValueError(f"config.json declares {declared}, expected {(architecture, class_count, weights_tag)}")


def compare_with_reference(reference: Callable[[Any], Any], graph: Path, seeds: Iterable[int], *, atol: float) -> float:
    """Run the reference and the graph on each seeded input; return the largest absolute difference."""
    import torch

    session = open_session(graph)
    differences = []
    for seed in seeds:
        sample = synthetic_input(seed, INTERFACE[INPUT])
        with torch.inference_mode():
            expected = reference(torch.from_numpy(sample)).numpy()
        (actual,) = session.run(list(OUTPUTS), {INPUT: sample})
        differences.append(require_matching_features(expected, actual, atol=atol))
    return max(differences)


def require_matching_features(expected: np.ndarray, actual: np.ndarray, *, atol: float) -> float:
    """Return the largest absolute difference, failing on a shape change, a non-finite value or a mismatch."""
    if expected.shape != actual.shape or list(actual.shape) != INTERFACE[OUTPUTS[0]]:
        raise ValueError(f"Unexpected shape for {OUTPUTS[0]}: {actual.shape}, expected {INTERFACE[OUTPUTS[0]]}")
    if not np.isfinite(actual).all():
        raise ValueError(f"Non-finite {OUTPUTS[0]}")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, err_msg=OUTPUTS[0])
    return float(np.abs(actual - expected).max())
