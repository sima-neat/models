"""Checkpoint config checks and ONNX Runtime numerical comparison helpers for DINOv3 ViT-H+/16's convert.py."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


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
    """Each output must have timm's shape, be finite and keep at least min_cosine with timm's output. Returns the
    least cosine similarity of an output."""
    similarities = []
    for name, want, got in zip(outputs, expected, actual, strict=True):
        if got.shape != want.shape or not np.isfinite(got).all():
            raise ValueError(f"{name} has shape {got.shape} or non-finite values; timm gives {want.shape}")
        similarities.append(cosine(want, got))
        if similarities[-1] < min_cosine:
            raise ValueError(f"{name} keeps cosine {similarities[-1]:.7f} with timm, below {min_cosine}")
    return min(similarities)


def timm_outputs(
    reference: Any,
    *,
    seeds: Iterable[int],
    synthetic_pixels: Callable[[int], np.ndarray],
) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Run timm's DINOv3 on each seeded input and return (pixels, expected outputs) pairs."""
    import torch

    samples = []
    with torch.inference_mode():
        for seed in seeds:
            pixels = synthetic_pixels(seed)
            expected = [output.numpy() for output in reference(torch.from_numpy(pixels))]
            samples.append((pixels, expected))
    return samples


def compare_graph_with_timm(
    expected_outputs: Sequence[tuple[np.ndarray, Sequence[np.ndarray]]],
    graph: Path,
    *,
    min_cosine: float,
    inputs: Mapping[str, list[int]],
    outputs: Mapping[str, list[int]],
) -> float:
    """Run the graph in ONNX Runtime on each seeded input; return the least cosine similarity of an output."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
    (input_name,) = inputs
    similarities = []
    for pixels, expected in expected_outputs:
        actual = session.run(list(outputs), {input_name: pixels})
        similarities.append(compare_embeddings(expected, actual, outputs=outputs, min_cosine=min_cosine))
    return min(similarities)
