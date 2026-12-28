"""Cut YOLOX-l at its nine raw heads for convert.py, before in-graph score sigmoid and grid decode."""

from __future__ import annotations

from pathlib import Path

import onnx
from model_utils.onnx_graph import finalize_graph, fold_constants, prune, rename_value, shapes

INPUT = "images"
IMAGE_SIZE = 640
CLASS_COUNT = 80
STRIDES = (8, 16, 32)
INPUT_SHAPE = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
SOURCE_OUTPUT_SHAPES = {"predictions": [1, sum((IMAGE_SIZE // s) ** 2 for s in STRIDES), CLASS_COUNT + 5]}
HEADS = {
    f"{role}_{level}": f"head.{branch}.{level}.weight"
    for level in range(len(STRIDES))
    for role, branch in (("bbox", "reg_preds"), ("objectness_logit", "obj_preds"), ("class_logit", "cls_preds"))
}
OUTPUT_SHAPES = {
    f"{role}_{level}": [1, channels, IMAGE_SIZE // stride, IMAGE_SIZE // stride]
    for level, stride in enumerate(STRIDES)
    for role, channels in (("bbox", 4), ("objectness_logit", 1), ("class_logit", CLASS_COUNT))
}
OUTPUTS = list(OUTPUT_SHAPES)


def prepare_model(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    model = onnx.load(source)
    onnx.checker.check_model(model)
    _require(shapes(model.graph.input) == {INPUT: INPUT_SHAPE}, f"inputs {shapes(model.graph.input)}")
    _require(shapes(model.graph.output) == SOURCE_OUTPUT_SHAPES, f"outputs {shapes(model.graph.output)}")

    cut_at_raw_heads(model)

    # Fold static Slice and Resize controls while preserving the backbone (including Focus) intact.
    path = output_dir / "yolox_l_heads.onnx"
    onnx.save(model, path)
    fold_constants(path, {INPUT: INPUT_SHAPE})

    model = finalize_graph(onnx.load(path), forbidden_ops=())
    _require(shapes(model.graph.output) == OUTPUT_SHAPES, "unexpected raw-head shapes")
    onnx.save(model, path)

    return path


def cut_at_raw_heads(model: onnx.ModelProto) -> None:
    # Prediction weights are stable upstream names. Derive their Conv outputs instead of guessing node indices.
    for name, weight in HEADS.items():
        candidates = [node for node in model.graph.node if node.op_type == "Conv" and node.input[1] == weight]
        _require(len(candidates) == 1, f"expected one prediction Conv using {weight}")
        rename_value(model, candidates[0].output[0], name)

    del model.graph.output[:]
    model.graph.output.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in OUTPUT_SHAPES.items()
    )
    prune(model)
    del model.graph.value_info[:]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported YOLOX graph: {message}")
