"""Checkpoint config checks and ONNX Runtime numerical comparison helpers for DINOv3 ViT-S+/16's convert.py."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from model_utils.onnx_graph import open_session, synthetic_input


def validate_config(directory: Path, architecture: str, hidden_size: int) -> None:
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    declared = (config.get("architecture"), config.get("num_features"))
    if declared != (architecture, hidden_size):
        raise ValueError(f"config.json declares {declared}, expected {(architecture, hidden_size)}")


def cosine(expected: np.ndarray, actual: np.ndarray) -> float:
    expected, actual = np.asarray(expected, np.float64).ravel(), np.asarray(actual, np.float64).ravel()
    return float(expected @ actual / (np.linalg.norm(expected) * np.linalg.norm(actual)))


def compare_embeddings(
    expected: Sequence[np.ndarray],
    actual: Sequence[np.ndarray],
    *,
    outputs: Iterable[str],
    min_cosine: float,
) -> float:
    similarities = []
    for name, want, got in zip(outputs, expected, actual, strict=True):
        if got.shape != want.shape or not np.isfinite(got).all():
            raise ValueError(f"{name} has shape {got.shape} or non-finite values; timm gives {want.shape}")
        similarities.append(cosine(want, got))
        if similarities[-1] < min_cosine:
            raise ValueError(f"{name} keeps cosine {similarities[-1]:.7f} with timm, below {min_cosine}")
    return min(similarities)


def compare_graph_with_timm(
    reference: Any,
    graph: Path,
    *,
    seeds: Iterable[int],
    min_cosine: float,
    inputs: Mapping[str, list[int]],
    outputs: Mapping[str, list[int]],
) -> float:
    """Run timm's DINOv3 and the graph on each seeded input and return the least cosine similarity."""
    import torch

    session = open_session(graph)
    (input_name,) = inputs
    similarities = []
    for seed in seeds:
        pixels = synthetic_input(seed, inputs[input_name])
        with torch.inference_mode():
            expected = [output.numpy() for output in reference(torch.from_numpy(pixels))]
        actual = session.run(list(outputs), {input_name: pixels})
        similarities.append(compare_embeddings(expected, actual, outputs=outputs, min_cosine=min_cosine))
    return min(similarities)
