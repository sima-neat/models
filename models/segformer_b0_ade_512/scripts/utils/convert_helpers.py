"""Provide convert.py with SegFormer-B0's constant folding, ONNX export checks, ORT session setup and logits check."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version


def fold_constants(path: Path, input_name: str, input_shape: list[int]) -> None:
    """Fold constants without running onnxsim's optimizer, which would fuse token Linears into 2D Gemms."""
    from onnxsim import simplify

    model, valid = simplify(
        onnx.load(path),
        # Its optimizer would fuse each token Linear into a 2D Gemm, whose bias the compiler mis-types.
        perform_optimization=False,
        overwrite_input_shapes={input_name: input_shape},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded SegFormer export")

    onnx.save(model, path)


def validate_export(path: Path, interface: dict[str, list[int]]) -> None:
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)

    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(interface):
        raise ValueError("Expected input pixel_values and output logits")

    for value in values:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != interface[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}")

    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def open_session(graph: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4

    return ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])


def compare_logits(
    expected: np.ndarray,
    actual: np.ndarray,
    *,
    rtol: float,
    atol: float,
    min_class_agreement: float,
) -> None:
    """The ONNX logits must match PyTorch's and pick the same class at nearly every pixel."""
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError(f"Unexpected or non-finite logits: {actual.shape} vs {expected.shape}")

    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
    agreement = float(np.mean(actual.argmax(1) == expected.argmax(1)))
    if agreement < min_class_agreement:
        raise ValueError(f"ONNX and PyTorch agree on only {agreement:.4%} of pixel classes")
