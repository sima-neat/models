"""Fix the INT8 ranges of named YOLO26n outputs with a QuantizeLinear and DequantizeLinear (QDQ) pair after each."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import helper, numpy_helper


def quantization_parameters(low: float, high: float) -> tuple[float, int]:
    """Return the asymmetric INT8 scale and zero point that map [low, high] onto [-128, 127]."""
    if not low < 0 < high:
        raise ValueError(f"an output range must contain 0: [{low}, {high}]")
    scale = (high - low) / 255
    return scale, int(round(-128 - low / scale))


def fix_output_ranges(model: onnx.ModelProto, ranges: dict[str, list[float]]) -> onnx.ModelProto:
    """Return a copy of the graph whose named outputs pass through a QDQ pair with each output's range.

    The compiler takes a QDQ pair's scale and zero point as that tensor's INT8 range in place of calibrating it.
    """
    model = onnx.ModelProto.FromString(model.SerializeToString())
    outputs = {value.name for value in model.graph.output}
    if not set(ranges) <= outputs:
        raise ValueError(f"no graph output named {sorted(set(ranges) - outputs)}, the outputs are {sorted(outputs)}")
    producers = {value: node for node in model.graph.node for value in node.output}
    consumed = {value for node in model.graph.node for value in node.input}
    unfixable = sorted(name for name in ranges if name not in producers or name in consumed)
    if unfixable:
        raise ValueError(f"{unfixable} must each be produced by a node and read by none, to take a QDQ pair after it")
    nodes = []
    for name, (low, high) in ranges.items():
        scale, zero_point = quantization_parameters(low, high)
        float_value = f"{name}/float"
        index = list(producers[name].output).index(name)
        producers[name].output[index] = float_value
        model.graph.initializer.extend(
            [
                numpy_helper.from_array(np.array(scale, np.float32), f"{name}/scale"),
                numpy_helper.from_array(np.array(zero_point, np.int8), f"{name}/zero_point"),
            ]
        )
        nodes += [
            helper.make_node(
                "QuantizeLinear",
                [float_value, f"{name}/scale", f"{name}/zero_point"],
                [f"{name}/quantized"],
                name=f"{name}/QuantizeLinear",
            ),
            helper.make_node(
                "DequantizeLinear",
                [f"{name}/quantized", f"{name}/scale", f"{name}/zero_point"],
                [name],
                name=f"{name}/DequantizeLinear",
            ),
        ]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model, full_check=True)
    return model
