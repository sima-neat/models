"""Cut the exported SuperPoint Open graph back to its raw heads, the interface of models/superpoint.

convert.py calls prepare_model; compile.py, utils/compile_helpers.py and baseline_accuracy.py import the graph
interface constants from here.

The export ends at upstream's dense outputs: the score map after softmax, depth-to-space, NMS and border removal,
and the L2-normalized descriptor map. The package keeps the tensors before those steps, the 65 keypoint logits and
the 256 descriptor channels on the 80x60 grid, because the application's decoder runs the steps itself.
"""

from __future__ import annotations

from pathlib import Path

import onnx
from keypoints import CELL, DESCRIPTOR_SIZE, HEIGHT, KEYPOINT_CHANNELS, WIDTH
from utils import surgery_helpers as graph

INPUT = "image"
INPUT_SHAPE = [1, 1, HEIGHT, WIDTH]
GRID = [HEIGHT // CELL, WIDTH // CELL]
SOURCE_OUTPUT_SHAPES = {"scores": [1, HEIGHT, WIDTH], "descriptors": [1, DESCRIPTOR_SIZE, *GRID]}
OUTPUT_SHAPES = {"logits": [1, KEYPOINT_CHANNELS, *GRID], "descriptors": [1, DESCRIPTOR_SIZE, *GRID]}
OUTPUTS = list(OUTPUT_SHAPES)


def prepare_model(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = onnx.load(source)
    onnx.checker.check_model(model)

    graph.require(graph.shapes(model.graph.input) == {INPUT: INPUT_SHAPE}, f"inputs {graph.shapes(model.graph.input)}")
    graph.require(
        graph.shapes(model.graph.output) == SOURCE_OUTPUT_SHAPES, f"outputs {graph.shapes(model.graph.output)}"
    )

    producers = {name: node for node in model.graph.node for name in node.output}
    softmax = [node for node in model.graph.node if node.op_type == "Softmax"]
    graph.require(len(softmax) == 1, f"{len(softmax)} Softmax nodes, expected the keypoint head's one")
    logits = softmax[0].input[0]
    graph.require(logits in producers and producers[logits].op_type == "Conv", f"no convolution produces {logits}")

    # F.normalize divides the descriptor head by its clamped L2 norm. The dividend is the raw head.
    normalize = producers.get("descriptors")
    graph.require(normalize is not None and normalize.op_type == "Div", "the descriptors do not end in a division")
    raw = normalize.input[0]
    graph.require(raw in producers and producers[raw].op_type == "Conv", f"no convolution produces {raw}")

    graph.rename_value(model, "descriptors", "unit_descriptors")
    graph.rename_value(model, logits, "logits")
    graph.rename_value(model, raw, "descriptors")
    del model.graph.output[:]
    model.graph.output.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in OUTPUT_SHAPES.items()
    )
    graph.prune(model)

    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)

    path = output_dir / "superpoint_open_heads.onnx"
    onnx.save(model, path)

    return path
