"""Cut SSD-MobileNet V1 from its normalized input to its raw heads for convert.py, before in-graph decode and NMS."""

from __future__ import annotations

from pathlib import Path

import onnx
from model_utils.onnx_graph import finalize_graph, prune, rename_value

IMAGE_SIZE = 300
# COCO category IDs 1 to 90 after the background class 0.
CLASS_COUNT = 91
GRIDS = (19, 10, 5, 3, 2, 1)
ANCHORS = (3, 6, 6, 6, 6, 6)

# The official graph takes an image of any size and returns decoded detections. The network reads NETWORK_INPUT,
# the resized image scaled to [-1, 1].
SOURCE_INPUTS = ["inputs"]
SOURCE_OUTPUTS = ["detection_boxes", "detection_classes", "detection_scores", "num_detections"]
NETWORK_INPUT = "Preprocessor/sub:0"

INPUT = "images"
INPUT_SHAPE = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
# Neat's Ssd decoder takes the box heads, then the class heads, each from the finest grid to the coarsest. Every head
# tensor is the output of the last convolution in its predictor.
HEADS = {
    f"{name}_{level}": f"BoxPredictor_{level}/{branch}/BiasAdd:0"
    for name, branch in (("ssd_loc", "BoxEncodingPredictor"), ("ssd_confidence", "ClassPredictor"))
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
    path = output_dir / "ssd_mobilenet_v1_heads.onnx"
    onnx.save(model, path)

    return path


def cut_at_raw_heads(model: onnx.ModelProto) -> None:
    producers = {name: node for node in model.graph.node for name in node.output}
    _require(NETWORK_INPUT in producers, f"no node produces {NETWORK_INPUT}")
    # Without its producer, the renamed value becomes the graph input, and prune drops the image preprocessing.
    model.graph.node.remove(producers[NETWORK_INPUT])
    rename_value(model, NETWORK_INPUT, INPUT)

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
        raise ValueError(f"Unsupported SSD-MobileNet V1 graph: {message}")
