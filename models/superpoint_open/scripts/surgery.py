"""Cut the exported SuperPoint Open graph back to its raw heads (65 keypoint logits and 256 descriptor channels).

convert.py calls prepare_model. compile.py and baseline_accuracy.py import interface constants.
"""

from __future__ import annotations

from pathlib import Path

import onnx
from keypoints import CELL, DESCRIPTOR_SIZE, HEIGHT, KEYPOINT_CHANNELS, WIDTH
from model_utils.onnx_graph import finalize_graph, prune, rename_value, shapes

INPUT = "image"
INPUT_SHAPE = [1, 1, HEIGHT, WIDTH]
GRID = [HEIGHT // CELL, WIDTH // CELL]
SOURCE_OUTPUT_SHAPES = {"scores": [1, HEIGHT, WIDTH], "descriptors": [1, DESCRIPTOR_SIZE, *GRID]}
OUTPUT_SHAPES = {"logits": [1, KEYPOINT_CHANNELS, *GRID], "descriptors": [1, DESCRIPTOR_SIZE, *GRID]}
OUTPUTS = list(OUTPUT_SHAPES)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported SuperPoint Open graph: {message}")


def prepare_model(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = onnx.load(source)
    onnx.checker.check_model(model)

    _require(shapes(model.graph.input) == {INPUT: INPUT_SHAPE}, f"inputs {shapes(model.graph.input)}")
    _require(shapes(model.graph.output) == SOURCE_OUTPUT_SHAPES, f"outputs {shapes(model.graph.output)}")

    producers = {name: node for node in model.graph.node for name in node.output}
    softmax = [node for node in model.graph.node if node.op_type == "Softmax"]
    _require(len(softmax) == 1, f"{len(softmax)} Softmax nodes, expected the keypoint head's one")
    logits = softmax[0].input[0]
    _require(logits in producers and producers[logits].op_type == "Conv", f"no convolution produces {logits}")

    # F.normalize divides the descriptor head by its clamped L2 norm. The dividend is the raw head.
    normalize = producers.get("descriptors")
    _require(normalize is not None and normalize.op_type == "Div", "the descriptors do not end in a division")
    raw = normalize.input[0]
    _require(raw in producers and producers[raw].op_type == "Conv", f"no convolution produces {raw}")

    rename_value(model, "descriptors", "unit_descriptors")
    rename_value(model, logits, "logits")
    rename_value(model, raw, "descriptors")
    del model.graph.output[:]
    model.graph.output.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in OUTPUT_SHAPES.items()
    )
    prune(model)
    model = finalize_graph(model, forbidden_ops=())

    path = output_dir / "superpoint_open_heads.onnx"
    onnx.save(model, path)

    return path
