"""Validate DA3-Small conversion inputs, run PyTorch/ONNX references, and supply export symbolics for convert.py."""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/utils/convert_helpers.py

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from model_utils.onnx_graph import open_session


def validate_config(directory: Path, preset: str, config: Any) -> None:
    """Require config.json in directory to match the package's declared preset."""
    from omegaconf import OmegaConf

    declared = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    # The Hugging Face mixin builds the network from the package preset that config.json names.
    if declared.get("model_name") != preset or OmegaConf.to_container(config) != declared.get("config"):
        raise ValueError(f"config.json does not describe the package's {preset} preset")


def sample_inputs(seeds: range, height: int, width: int, mean: np.ndarray, std: np.ndarray) -> list[np.ndarray]:
    """Seeded normalized noise images and one smooth RGB gradient."""
    samples = [np.random.RandomState(seed).uniform(0, 1, (height, width, 3)).astype(np.float32) for seed in seeds]
    y, x = np.meshgrid(
        np.linspace(0, 1, height, dtype=np.float32), np.linspace(0, 1, width, dtype=np.float32), indexing="ij"
    )
    samples.append(np.stack([x, y, (x + y) / 2], axis=-1))
    return [np.ascontiguousarray(((image - mean) / std).transpose(2, 0, 1)[None]) for image in samples]


def pytorch_outputs(upstream: Any, samples: list[np.ndarray]) -> list[list[np.ndarray]]:
    """The upstream depth and confidence maps of each sample."""
    import torch

    with torch.inference_mode():
        return [[value.numpy() for value in upstream(torch.from_numpy(sample))] for sample in samples]


def cartesian_product(graph: Any, values: Any) -> Any:
    """Lower a pair of 1-D tensors in torch.cartesian_prod to ONNX broadcasting, in the same row order."""
    import torch
    from torch.onnx import symbolic_helper

    rows, columns = symbolic_helper._unpack_list(values)

    def constant(items: list[int]) -> Any:
        return graph.op("Constant", value_t=torch.tensor(items, dtype=torch.int64))

    shape = graph.op("Concat", graph.op("Shape", rows), graph.op("Shape", columns), axis_i=0)
    left = graph.op("Expand", graph.op("Unsqueeze", rows, constant([1])), shape)
    right = graph.op("Expand", graph.op("Unsqueeze", columns, constant([0])), shape)
    pairs = graph.op(
        "Concat", graph.op("Unsqueeze", left, constant([2])), graph.op("Unsqueeze", right, constant([2])), axis_i=2
    )
    return graph.op("Reshape", pairs, constant([-1, 2]))


def onnx_outputs(
    graph: Path, samples: list[np.ndarray], inputs: tuple[str, ...], outputs: tuple[str, ...]
) -> list[list[np.ndarray]]:
    """Run samples through the ONNX graph and return depth and confidence maps."""
    session = open_session(graph)
    (name,) = inputs

    return [session.run(list(outputs), {name: sample}) for sample in samples]
