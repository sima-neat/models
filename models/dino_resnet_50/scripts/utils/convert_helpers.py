"""ONNX Runtime numerical comparison helpers for DINO ResNet-50's convert.py."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from model_utils.onnx_graph import open_session, synthetic_input


def cosine(expected: np.ndarray, actual: np.ndarray) -> float:
    expected, actual = (np.asarray(value, np.float64).ravel() for value in (expected, actual))
    return float(expected @ actual / (np.linalg.norm(expected) * np.linalg.norm(actual)))


def compare_outputs(
    name: str,
    expected: np.ndarray,
    actual: np.ndarray,
    *,
    interface: Mapping[str, list[int]],
    min_cosine: float,
) -> float:
    if expected.shape != actual.shape or list(actual.shape) != interface[name]:
        raise ValueError(f"Unexpected shape for {name}: {actual.shape}")
    if not np.isfinite(actual).all():
        raise ValueError(f"Non-finite {name}")
    similarity = cosine(expected, actual)
    if similarity < min_cosine:
        raise ValueError(
            f"{name} has cosine similarity {similarity:.6f} with torchvision's network (least {min_cosine})"
        )
    return similarity


def compare_graph_with_torchvision(
    reference: Any,
    graph: Path,
    *,
    seeds: Iterable[int],
    min_cosine: float,
    input_name: str,
    outputs: Sequence[str],
    interface: Mapping[str, list[int]],
) -> float:
    """Run torchvision's network and the graph on each seeded input and return the least cosine similarity."""
    import torch

    session = open_session(graph)
    similarities = []
    for seed in seeds:
        sample = synthetic_input(seed, interface[input_name])
        with torch.inference_mode():
            expected = [value.numpy() for value in reference(torch.from_numpy(sample))]
        actual = session.run(list(outputs), {input_name: sample})
        similarities += [
            compare_outputs(name, want, got, interface=interface, min_cosine=min_cosine)
            for name, want, got in zip(outputs, expected, actual, strict=True)
        ]
    return min(similarities)
