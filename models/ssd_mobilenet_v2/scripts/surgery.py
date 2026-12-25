"""Give SSD-MobileNet V2's raw heads the names and order Neat's Ssd decoder reads, for convert.py."""

from __future__ import annotations

from pathlib import Path

import onnx
from model_utils.onnx_graph import finalize_graph, rename_value, shapes

IMAGE_SIZE = 300
# COCO category IDs 1 to 90 after the background class 0.
CLASS_COUNT = 91
GRIDS = (19, 10, 5, 3, 2, 1)
ANCHORS = (3, 6, 6, 6, 6, 6)

# The source graph starts at the normalized image and ends at the raw heads, which alternate between boxes and classes.
NETWORK_INPUT = "FeatureExtractor/MobilenetV2/MobilenetV2/input:0"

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
    _require(shapes(model.graph.input) == {NETWORK_INPUT: INPUT_SHAPE}, f"inputs {shapes(model.graph.input)}")
    source_shapes = {head: OUTPUT_SHAPES[name] for name, head in HEADS.items()}
    _require(shapes(model.graph.output) == source_shapes, f"outputs {shapes(model.graph.output)}")

    name_raw_heads(model)

    model = finalize_graph(model)
    path = output_dir / "ssd_mobilenet_v2_heads.onnx"
    onnx.save(model, path)

    return path


def name_raw_heads(model: onnx.ModelProto) -> None:
    producers = {name: node for node in model.graph.node for name in node.output}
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


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported SSD-MobileNet V2 graph: {message}")
