"""Provide convert.py with YOLO-World S's graph interfaces and PyTorch/ONNX Runtime comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from model_utils.onnx_graph import open_session
from surgery import (
    CALIBRATION_PROMPT_ROWS,
    DETECTOR_GRAPH,
    DETECTOR_INPUTS,
    SLOTS,
    TEXT_CALIBRATION_GRAPH,
    TEXT_ENCODER_GRAPH,
    TEXT_INPUTS,
)

# Each graph's (inputs, outputs) in declared order. The calibration graph encodes prompts in rows.
INTERFACES = {
    TEXT_ENCODER_GRAPH: (TEXT_INPUTS, {"text_embeddings": (1, 512, 1, 1)}),
    DETECTOR_GRAPH: (
        DETECTOR_INPUTS,
        {
            **{f"bbox_dfl_s{stride}": (1, 64, 640 // stride, 640 // stride) for stride in (8, 16, 32)},
            **{f"class_prob_s{stride}": (1, SLOTS, 640 // stride, 640 // stride) for stride in (8, 16, 32)},
        },
    ),
    TEXT_CALIBRATION_GRAPH: (
        {name: (*shape[:2], CALIBRATION_PROMPT_ROWS, shape[3]) for name, shape in TEXT_INPUTS.items()},
        {"text_embeddings": (1, 512, CALIBRATION_PROMPT_ROWS, 1)},
    ),
}


def compare_with_pytorch(
    modules: dict[str, tuple[Any, list[str]]],
    graphs: dict[str, Path],
    inputs_by_graph: dict[str, dict[str, np.ndarray]],
    *,
    rtol: float,
    atol: float,
    box_atol: float,
) -> None:
    for name, inputs in inputs_by_graph.items():
        module, outputs = modules[name]
        session = open_session(graphs[name])
        expected = module_outputs(module, inputs)
        actual = session.run(outputs, inputs)

        for output, value, reference in zip(outputs, actual, expected, strict=True):
            tolerance = box_atol if output.startswith("bbox_dfl") else atol
            np.testing.assert_allclose(value, reference, rtol=rtol, atol=tolerance, err_msg=output)


def module_outputs(module: Any, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
    import torch

    with torch.inference_mode():
        outputs = module(*(torch.from_numpy(value) for value in inputs.values()))

    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)

    return [output.numpy() for output in outputs]
