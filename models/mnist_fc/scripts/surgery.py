"""Rewrite the exported MNIST MLP as convolutions for convert.py.

The export normalizes nothing and flattens nothing: it takes 784 normalized pixels and returns probabilities. The
rewritten graph takes the 28x28 image scaled to 0-1 and returns logits, and every tensor stays 4D for the MLA:

    pixels -> Gemm -> Relu -> Gemm -> Relu -> Gemm -> Softmax
    image  -> Conv 28x28 -> Relu -> Conv 1x1 -> Relu -> Conv 1x1 -> logits
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from model_utils.onnx_graph import finalize_graph, index_graph
from onnx import helper, numpy_helper

INPUT = "image"
OUTPUT = "logits"
INPUT_SHAPE = [1, 1, 28, 28]
OUTPUT_SHAPE = [1, 10, 1, 1]
PIXELS = 28 * 28
# MNIST's normalization of the training pixels, scaled to 0-1.
MEAN, STD = np.float32(0.1307), np.float32(0.3081)
OPERATORS = ["Gemm", "Relu", "Gemm", "Relu", "Gemm", "Softmax"]


def prepare_model(source: Path, output_dir: Path) -> Path:
    exported = onnx.load(source)
    operators = [node.op_type for node in exported.graph.node]
    if operators != OPERATORS:
        raise ValueError(f"expected the operators {OPERATORS}, got {operators}")

    constants = index_graph(exported).constants
    layers = [(constants[node.input[1]], constants[node.input[2]]) for node in exported.graph.node[0:5:2]]
    layers[0] = fold_normalization(*layers[0])

    # The Softmax keeps the order of the classes, so the application applies it to the ten logits.
    model = finalize_graph(convolution_graph(layers, exported.opset_import[0].version, exported.ir_version))

    path = output_dir / "mnist_fc_convolutions.onnx"
    onnx.save(model, path)

    return path


def fold_normalization(weights: np.ndarray, bias: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Take 0-1 pixels in place of (pixels - MEAN) / STD."""
    return weights / STD, bias - MEAN / STD * weights.sum(axis=1)


def convolution_graph(layers: list[tuple[np.ndarray, np.ndarray]], opset: int, ir_version: int) -> onnx.ModelProto:
    """Build the layers as convolutions, the first over the whole image and the others over one position."""
    nodes, initializers = [], []
    value = INPUT
    for index, (weights, bias) in enumerate(layers):
        name = f"layer_{index}"
        # A 28x28 kernel on a 28x28 image is the Gemm's product over the row-major pixels.
        kernel = INPUT_SHAPE[1:] if index == 0 else [weights.shape[1], 1, 1]
        initializers += [
            numpy_helper.from_array(weights.reshape(len(weights), *kernel), f"{name}.weight"),
            numpy_helper.from_array(bias, f"{name}.bias"),
        ]

        last = index == len(layers) - 1
        result = OUTPUT if last else f"{name}.conv"
        nodes.append(helper.make_node("Conv", [value, f"{name}.weight", f"{name}.bias"], [result], name=f"{name}/Conv"))
        if not last:
            value = f"{name}.relu"
            nodes.append(helper.make_node("Relu", [result], [value], name=f"{name}/Relu"))

    graph = helper.make_graph(
        nodes,
        "mnist_fc",
        [helper.make_tensor_value_info(INPUT, onnx.TensorProto.FLOAT, INPUT_SHAPE)],
        [helper.make_tensor_value_info(OUTPUT, onnx.TensorProto.FLOAT, OUTPUT_SHAPE)],
        initializers,
    )

    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=ir_version)
