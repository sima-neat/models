"""Cut RetinaFace MobileNet 0.25 at its nine raw heads for convert.py, before upstream flattens and joins them."""

from __future__ import annotations

from pathlib import Path

import onnx
from model_utils.onnx_graph import finalize_graph, fold_constants, prune, rename_value, shapes

INPUT = "image"
IMAGE_SIZE = 640
STRIDES = (8, 16, 32)
ANCHORS_PER_CELL = 2
INPUT_SHAPE = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
ANCHOR_COUNT = sum(ANCHORS_PER_CELL * (IMAGE_SIZE // stride) ** 2 for stride in STRIDES)
SOURCE_OUTPUT_SHAPES = {
    "boxes": [1, ANCHOR_COUNT, 4],
    "scores": [1, ANCHOR_COUNT, 2],
    "landmarks": [1, ANCHOR_COUNT, 10],
}
# Each head's upstream module list, and the values it predicts for one anchor.
HEAD_MODULES = {"landmarks": ("LandmarkHead", 10), "bbox": ("BboxHead", 4), "class_logit": ("ClassHead", 2)}
# The coarsest level comes first within each head, the order the face-detector application reads the outputs in.
LEVELS = tuple(reversed(range(len(STRIDES))))
HEADS = {
    f"{role}_{level}": f"{module}.{level}.conv1x1.weight"
    for role, (module, _) in HEAD_MODULES.items()
    for level in LEVELS
}
# Upstream moves each head's channels last before flattening it, and the cut keeps that layout: rows, columns, then
# the values of the cell's anchors.
CHANNELS_LAST = [0, 2, 3, 1]
OUTPUT_SHAPES = {
    f"{role}_{level}": [1, IMAGE_SIZE // STRIDES[level], IMAGE_SIZE // STRIDES[level], ANCHORS_PER_CELL * values]
    for role, (_, values) in HEAD_MODULES.items()
    for level in LEVELS
}
OUTPUTS = list(OUTPUT_SHAPES)


def prepare_model(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    model = onnx.load(source)
    onnx.checker.check_model(model)
    _require(shapes(model.graph.input) == {INPUT: INPUT_SHAPE}, f"inputs {shapes(model.graph.input)}")
    _require(shapes(model.graph.output) == SOURCE_OUTPUT_SHAPES, f"outputs {shapes(model.graph.output)}")

    cut_at_raw_heads(model)

    path = output_dir / "retinaface_mobilenet_0_25_heads.onnx"
    onnx.save(model, path)
    fold_constants(path, {INPUT: INPUT_SHAPE})

    model = finalize_graph(onnx.load(path))
    _require(shapes(model.graph.output) == OUTPUT_SHAPES, f"raw-head shapes {shapes(model.graph.output)}")
    onnx.save(model, path)

    return path


def cut_at_raw_heads(model: onnx.ModelProto) -> None:
    # Prediction weights are stable upstream names. Derive each head's tensor from its Conv instead of a node index.
    for name, weight in HEADS.items():
        convs = [node for node in model.graph.node if node.op_type == "Conv" and node.input[1] == weight]
        _require(len(convs) == 1, f"expected one prediction Conv using {weight}")

        readers = [node for node in model.graph.node if convs[0].output[0] in node.input]
        _require([node.op_type for node in readers] == ["Transpose"], f"expected one Transpose after {weight}")
        permutation = list(onnx.helper.get_node_attr_value(readers[0], "perm"))
        _require(permutation == CHANNELS_LAST, f"Transpose after {weight} permutes {permutation}")

        rename_value(model, readers[0].output[0], name)

    del model.graph.output[:]
    model.graph.output.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in OUTPUT_SHAPES.items()
    )
    prune(model)
    del model.graph.value_info[:]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported RetinaFace graph: {message}")
