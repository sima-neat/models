"""Validate DA3-Small conversion inputs and exports, run references, and fold constants for convert.py."""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/utils/convert_helpers.py

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version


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


def fold_constants(path: Path) -> None:
    """Fold static constants in an exported ONNX graph without running graph optimizations."""
    from onnxsim import simplify

    model, valid = simplify(onnx.load(path), perform_optimization=False)
    if not valid:
        raise RuntimeError("ONNX constant folding failed")

    onnx.save(model, path)


def validate_export(path: Path, interface: dict[str, list[int]]) -> None:
    """Check the exported ONNX graph against the shared opset and declared float32 interface."""
    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)
    require_onnx_opset_version(model)
    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(interface):
        raise ValueError("expected image, depth and depth_conf")
    for value in values:
        tensor = value.type.tensor_type
        shape = [dimension.dim_value for dimension in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != interface[value.name]:
            raise ValueError(f"unexpected input/output: {value.name}")


def onnx_outputs(
    graph: Path, samples: list[np.ndarray], inputs: tuple[str, ...], outputs: tuple[str, ...]
) -> list[list[np.ndarray]]:
    """The ONNX graph's depth and confidence maps of each sample."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
    (name,) = inputs

    return [session.run(list(outputs), {name: sample}) for sample in samples]
