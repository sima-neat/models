"""Checkpoint config checks and ONNX Runtime numerical comparison helpers for DINOv3 ConvNeXt Large's convert.py."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def validate_config(directory: Path, architecture: str, hidden_size: int) -> None:
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    declared = (config.get("architecture"), config.get("num_classes"), config.get("num_features"))
    if declared != (architecture, 0, hidden_size):
        raise ValueError(f"config.json declares {declared}, expected {(architecture, 0, hidden_size)}")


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
    """Return the output's cosine similarity with timm's, failing on a shape change, NaN or a low cosine."""
    if expected.shape != actual.shape or list(actual.shape) != interface[name]:
        raise ValueError(f"Unexpected shape for {name}: {actual.shape}")
    if not np.isfinite(actual).all():
        raise ValueError(f"Non-finite {name}")
    similarity = cosine(expected, actual)
    if similarity < min_cosine:
        raise ValueError(f"{name} has cosine similarity {similarity:.6f} with timm's network (least {min_cosine})")
    return similarity


def compare_graph_with_timm(
    reference: Any,
    graph: Path,
    *,
    seeds: Iterable[int],
    min_cosine: float,
    input_name: str,
    outputs: Sequence[str],
    interface: Mapping[str, list[int]],
    synthetic: Callable[[int], np.ndarray],
) -> float:
    """Run timm's network and the graph on each seeded input; return the least cosine similarity of an output."""
    import onnxruntime as ort
    import torch

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
    similarities = []
    for seed in seeds:
        sample = synthetic(seed)
        with torch.inference_mode():
            expected = [value.numpy() for value in reference(torch.from_numpy(sample))]
        actual = session.run(list(outputs), {input_name: sample})
        similarities += [
            compare_outputs(name, want, got, interface=interface, min_cosine=min_cosine)
            for name, want, got in zip(outputs, expected, actual, strict=True)
        ]
    return min(similarities)
