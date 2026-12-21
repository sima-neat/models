"""Checkpoint config checks, constant folding, ONNX validation, and PyTorch comparison for DenseNet-161's convert.py."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version


def validate_config(directory: Path, architecture: str, class_count: int) -> None:
    """Require config.json to declare the expected timm architecture and ImageNet class count."""
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    declared = (config.get("architecture"), config.get("num_classes"))
    if declared != (architecture, class_count):
        raise ValueError(f"config.json declares {declared}, expected {(architecture, class_count)}")


def synthetic_input(seed: int, shape: Sequence[int]) -> np.ndarray:
    """Return one seeded standard-normal float32 input batch."""
    return np.random.RandomState(seed).standard_normal(shape).astype(np.float32)


def fold_constants(path: Path, input_name: str, input_shape: list[int]) -> None:
    """Fold static constants in the exported ONNX graph without running onnxsim's optimizer."""
    from onnxsim import simplify

    model, valid = simplify(
        onnx.load(path),
        perform_optimization=False,
        overwrite_input_shapes={input_name: input_shape},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded export")
    onnx.save(model, path)


def validate_export(path: Path, interface: dict[str, list[int]], outputs: Sequence[str]) -> None:
    """Check opset, input/output names, float32 static shapes, and self-contained initializers."""
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)

    inputs = [value.name for value in model.graph.input]
    output_names = [value.name for value in model.graph.output]
    if inputs != ["pixel_values"] or output_names != list(outputs):
        raise ValueError(f"Expected the input pixel_values and the output logits, found {inputs} and {output_names}")

    for value in [*model.graph.input, *model.graph.output]:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != interface[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}")

    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def compare_with_pytorch(
    model: Any,
    path: Path,
    seeds: Sequence[int],
    interface: dict[str, list[int]],
    outputs: Sequence[str],
    *,
    rtol: float,
    atol: float,
) -> None:
    """Run seeded inputs through the timm model and the exported ONNX graph and require matching logits."""
    import onnxruntime as ort
    import torch

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

    for seed in seeds:
        sample = synthetic_input(seed, interface["pixel_values"])
        with torch.inference_mode():
            expected = model(torch.from_numpy(sample)).numpy()
        (actual,) = session.run(list(outputs), {"pixel_values": sample})
        require_matching_logits(expected, actual, interface["logits"], rtol=rtol, atol=atol)


def require_matching_logits(
    expected: np.ndarray,
    actual: np.ndarray,
    expected_shape: list[int],
    *,
    rtol: float,
    atol: float,
) -> None:
    """Verify logit shape, finiteness, and numerical agreement within rtol and atol."""
    if expected.shape != actual.shape or list(expected.shape) != expected_shape:
        raise ValueError(f"Expected logits of shape {expected_shape}, got {expected.shape} and {actual.shape}")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("Non-finite logits")
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg="logits")
