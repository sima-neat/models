"""Provide convert.py with YOLO-World S's ONNX interface checks and PyTorch/ONNX Runtime comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version
from surgery import (
    CALIBRATION_PROMPT_ROWS,
    DETECTOR_GRAPH,
    DETECTOR_INPUTS,
    SLOTS,
    TEXT_CALIBRATION_GRAPH,
    TEXT_ENCODER_GRAPH,
    TEXT_INPUTS,
)

# Each graph's inputs and then its outputs, in order. The calibration graph encodes prompts in rows.
INTERFACES = {
    TEXT_ENCODER_GRAPH: {**TEXT_INPUTS, "text_embeddings": (1, 512, 1, 1)},
    DETECTOR_GRAPH: {
        **DETECTOR_INPUTS,
        **{f"bbox_dfl_s{stride}": (1, 64, 640 // stride, 640 // stride) for stride in (8, 16, 32)},
        **{f"class_prob_s{stride}": (1, SLOTS, 640 // stride, 640 // stride) for stride in (8, 16, 32)},
    },
    TEXT_CALIBRATION_GRAPH: {
        **{name: (*shape[:2], CALIBRATION_PROMPT_ROWS, shape[3]) for name, shape in TEXT_INPUTS.items()},
        "text_embeddings": (1, 512, CALIBRATION_PROMPT_ROWS, 1),
    },
}


def validate_export(path: Path) -> None:
    """Check the written graph's opset and its fixed float32 interface."""
    model = onnx.load(path, load_external_data=False)
    require_onnx_opset_version(model)

    interface = INTERFACES[path.name]
    values = [*model.graph.input, *model.graph.output]
    names = [value.name for value in values]
    if names != list(interface):
        raise ValueError(f"{path.name}: expected inputs and outputs {list(interface)}, got {names}")

    for value in values:
        tensor = value.type.tensor_type
        dtype = onnx.TensorProto.DataType.Name(tensor.elem_type)
        shape = tuple(dimension.dim_value for dimension in tensor.shape.dim)
        if dtype != "FLOAT" or shape != interface[value.name]:
            raise ValueError(
                f"{path.name}: expected FLOAT {interface[value.name]} for {value.name}, got {dtype} {shape}"
            )

    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError(f"{path.name}: this conversion requires one self-contained ONNX file")


def compare_with_pytorch(
    modules: dict[str, tuple[Any, list[str]]],
    graphs: dict[str, Path],
    inputs_by_graph: dict[str, dict[str, np.ndarray]],
    *,
    rtol: float,
    atol: float,
    box_atol: float,
) -> None:
    """Compare each exported graph in ONNX Runtime with its PyTorch module on the export's inputs."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4

    for name, inputs in inputs_by_graph.items():
        module, outputs = modules[name]
        session = ort.InferenceSession(str(graphs[name]), options, providers=["CPUExecutionProvider"])
        expected = module_outputs(module, inputs)
        actual = session.run(outputs, inputs)

        for output, value, reference in zip(outputs, actual, expected, strict=True):
            tolerance = box_atol if output.startswith("bbox_dfl") else atol
            np.testing.assert_allclose(value, reference, rtol=rtol, atol=tolerance, err_msg=output)


def module_outputs(module: Any, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Run the PyTorch module on NumPy inputs and return its outputs in order."""
    import torch

    with torch.inference_mode():
        outputs = module(*(torch.from_numpy(value) for value in inputs.values()))

    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)

    return [output.numpy() for output in outputs]
