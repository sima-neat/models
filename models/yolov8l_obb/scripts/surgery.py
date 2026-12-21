"""Cut YOLOv8l-obb at its raw OBB heads for convert.py, before the in-graph DFL, sigmoid and rotated-box decode."""

from __future__ import annotations

from pathlib import Path

import onnx
from model_utils.onnx_graph import finalize_graph, prune, rename_value, shapes

IMAGE_SIZE = 1024
CLASS_COUNT = 15
REG_MAX = 16
STRIDES = (8, 16, 32)
ANCHOR_COUNT = sum((IMAGE_SIZE // stride) ** 2 for stride in STRIDES)

INPUT = "images"
INPUT_SHAPE = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
# Each exported anchor is x, y, w, h, the 15 class scores and the angle.
SOURCE_OUTPUT_SHAPES = {"output0": [1, 4 + CLASS_COUNT + 1, ANCHOR_COUNT]}
# DFL box logits (cv2), class logits (cv3), then angle logits (cv4), each from P3 to P5. Every head tensor is the
# output of the last convolution in its branch, before the DFL softmax and the class and angle sigmoids.
HEADS = {
    f"{name}_{level}": f"/model.22/{branch}.{level}/{branch}.{level}.2/Conv_output_0"
    for name, branch in (("bbox", "cv2"), ("class_logit", "cv3"), ("angle", "cv4"))
    for level in range(len(STRIDES))
}
OUTPUT_SHAPES = {
    f"{name}_{level}": [1, channels, IMAGE_SIZE // stride, IMAGE_SIZE // stride]
    for name, channels in (("bbox", 4 * REG_MAX), ("class_logit", CLASS_COUNT), ("angle", 1))
    for level, stride in enumerate(STRIDES)
}
OUTPUTS = list(OUTPUT_SHAPES)


def prepare_model(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    model = onnx.load(source)
    onnx.checker.check_model(model)
    _require(shapes(model.graph.input) == {INPUT: INPUT_SHAPE}, f"inputs {shapes(model.graph.input)}")
    _require(shapes(model.graph.output) == SOURCE_OUTPUT_SHAPES, f"outputs {shapes(model.graph.output)}")

    cut_at_raw_heads(model)
    model = finalize_graph(model)

    path = output_dir / "yolov8l_obb_heads.onnx"
    onnx.save(model, path)

    return path


def cut_at_raw_heads(model: onnx.ModelProto) -> None:
    producers = {name: node for node in model.graph.node for name in node.output}
    for name, head in HEADS.items():
        _require(head in producers and producers[head].op_type == "Conv", f"no Conv produces {head}")
        rename_value(model, head, name)

    del model.graph.output[:]
    model.graph.output.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in OUTPUT_SHAPES.items()
    )
    prune(model)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported YOLOv8l-obb graph: {message}")
