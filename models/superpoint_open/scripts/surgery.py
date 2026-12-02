"""Cut the converted SuperPoint Open graph back to its raw heads, the interface of models/superpoint.

The conversion ends at upstream's dense outputs: the score map after softmax, depth-to-space, NMS and border removal,
and the L2-normalized descriptor map. The package keeps the tensors before those steps, the 65 keypoint logits and
the 256 descriptor channels on the 80x60 grid, because the application's decoder runs the steps itself.
"""

from __future__ import annotations

from pathlib import Path

import onnx
from keypoints import CELL, DESCRIPTOR_SIZE, HEIGHT, KEYPOINT_CHANNELS, WIDTH

INPUT = "image"
INPUT_SHAPE = [1, 1, HEIGHT, WIDTH]
GRID = [HEIGHT // CELL, WIDTH // CELL]
SOURCE_OUTPUT_SHAPES = {"scores": [1, HEIGHT, WIDTH], "descriptors": [1, DESCRIPTOR_SIZE, *GRID]}
OUTPUT_SHAPES = {"logits": [1, KEYPOINT_CHANNELS, *GRID], "descriptors": [1, DESCRIPTOR_SIZE, *GRID]}
OUTPUTS = list(OUTPUT_SHAPES)
# The last layer of each head: a convolution, with its batch norm when the export did not fold it.
HEAD_OPERATORS = {"Conv", "BatchNormalization"}


def _require(condition, message):
    if not condition:
        raise ValueError(f"Unsupported SuperPoint Open graph: {message}")


def _shapes(values) -> dict[str, list[int]]:
    return {value.name: [dimension.dim_value for dimension in value.type.tensor_type.shape.dim] for value in values}


def _rename_value(model: onnx.ModelProto, old: str, new: str) -> None:
    for node in model.graph.node:
        for values in (node.input, node.output):
            for index, value in enumerate(values):
                if value == old:
                    values[index] = new


def _prune(model: onnx.ModelProto) -> None:
    """Drop nodes and initializers that no longer reach a graph output."""
    needed = {value.name for value in model.graph.output}
    kept = []
    for node in reversed(model.graph.node):
        if any(name in needed for name in node.output):
            kept.append(node)
            needed.update(node.input)
    del model.graph.node[:]
    model.graph.node.extend(reversed(kept))
    initializers = [value for value in model.graph.initializer if value.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)


def prepare_model(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = onnx.load(source)
    onnx.checker.check_model(model)
    _require(_shapes(model.graph.input) == {INPUT: INPUT_SHAPE}, f"inputs {_shapes(model.graph.input)}")
    _require(_shapes(model.graph.output) == SOURCE_OUTPUT_SHAPES, f"outputs {_shapes(model.graph.output)}")
    producers = {name: node for node in model.graph.node for name in node.output}
    softmax = [node for node in model.graph.node if node.op_type == "Softmax"]
    _require(len(softmax) == 1, f"{len(softmax)} Softmax nodes, expected the keypoint head's one")
    logits = softmax[0].input[0]
    _require(logits in producers and producers[logits].op_type in HEAD_OPERATORS, f"no head layer produces {logits}")
    # F.normalize divides the descriptor head by its clamped L2 norm; the dividend is the raw head.
    normalize = producers.get("descriptors")
    _require(normalize is not None and normalize.op_type == "Div", "the descriptors do not end in a division")
    raw = normalize.input[0]
    _require(raw in producers and producers[raw].op_type in HEAD_OPERATORS, f"no head layer produces {raw}")

    _rename_value(model, "descriptors", "unit_descriptors")
    _rename_value(model, logits, "logits")
    _rename_value(model, raw, "descriptors")
    del model.graph.output[:]
    model.graph.output.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in OUTPUT_SHAPES.items()
    )
    _prune(model)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    path = output_dir / "superpoint_open_heads.onnx"
    onnx.save(model, path)
    return path
