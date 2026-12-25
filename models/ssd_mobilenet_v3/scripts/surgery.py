"""Cut SSD-MobileNet V3 from its normalized input to its raw heads for convert.py, before in-graph decode and NMS."""

from __future__ import annotations

from pathlib import Path

import onnx
from model_utils.onnx_graph import finalize_graph, prune, rename_value

IMAGE_SIZE = 320
# COCO category IDs 1 to 90 after the background class 0.
CLASS_COUNT = 91
GRIDS = (20, 10, 5, 3, 2, 1)
ANCHORS = (6, 6, 6, 6, 6, 6)

# The export takes a [0, 1] image and returns decoded detections. The network reads the image after TorchVision's
# normalization and resize, at its first convolution.
SOURCE_INPUTS = ["image"]
SOURCE_OUTPUTS = ["boxes", "scores", "labels"]
FIRST_CONV = "/detector/backbone/features.0/features.0.0/features.0.0.0/Conv"

INPUT = "images"
INPUT_SHAPE = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
# Neat's Ssd decoder takes the box heads, then the class heads, each from the finest grid to the coarsest. Every head
# tensor is the output of the last convolution in its predictor.
HEADS = {
    f"{name}_{level}": f"/detector/head/{branch}_head/module_list.{level}/module_list.{level}.1/Conv_output_0"
    for name, branch in (("ssd_loc", "regression"), ("ssd_confidence", "classification"))
    for level in range(len(GRIDS))
}
OUTPUT_SHAPES = {
    f"{name}_{level}": [1, anchors * values, grid, grid]
    for name, values in (("ssd_loc", 4), ("ssd_confidence", CLASS_COUNT))
    for level, (anchors, grid) in enumerate(zip(ANCHORS, GRIDS))
}
OUTPUTS = list(OUTPUT_SHAPES)


def prepare_model(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    model = onnx.load(source)
    onnx.checker.check_model(model)
    inputs = [value.name for value in model.graph.input]
    outputs = [value.name for value in model.graph.output]
    _require(inputs == SOURCE_INPUTS, f"inputs {inputs}")
    _require(outputs == SOURCE_OUTPUTS, f"outputs {outputs}")

    cut_at_raw_heads(model)

    model = finalize_graph(model)
    path = output_dir / "ssd_mobilenet_v3_heads.onnx"
    onnx.save(model, path)

    return path


def cut_at_raw_heads(model: onnx.ModelProto) -> None:
    producers = {name: node for node in model.graph.node for name in node.output}
    first_convs = [node for node in model.graph.node if node.name == FIRST_CONV and node.op_type == "Conv"]
    _require(len(first_convs) == 1, f"expected one Conv named {FIRST_CONV}, found {len(first_convs)}")
    network_input = first_convs[0].input[0]
    _require(network_input in producers, f"no node produces {network_input}")
    # Without its producer, the renamed value becomes the graph input, and prune drops the image preprocessing.
    model.graph.node.remove(producers[network_input])
    rename_value(model, network_input, INPUT)

    for name, head in HEADS.items():
        _require(head in producers and producers[head].op_type == "Conv", f"no Conv produces {head}")
        rename_value(model, head, name)

    del model.graph.input[:]
    model.graph.input.append(onnx.helper.make_tensor_value_info(INPUT, onnx.TensorProto.FLOAT, INPUT_SHAPE))
    del model.graph.output[:]
    model.graph.output.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in OUTPUT_SHAPES.items()
    )
    prune(model)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported SSD-MobileNet V3 graph: {message}")
