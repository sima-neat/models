"""Expose the nine YOLOX raw heads for Neat's interleaved YOLOX decoder.

Cut before upstream score sigmoid, concatenation, flattening and grid decode. Preserve the original
backbone, including Focus: no performance benefit is assumed from rewriting an already-supported stem.

convert.py calls prepare_model on the checked export. compile.py and baseline_accuracy.py read the interface
constants.
"""

from pathlib import Path

import onnx
from utils import surgery_helpers as graph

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
    """Write the checked export, cut at its nine raw heads, to output_dir and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)

    model = onnx.load(source)
    onnx.checker.check_model(model)
    graph.require(graph.shapes(model.graph.input) == {INPUT: INPUT_SHAPE}, f"inputs {graph.shapes(model.graph.input)}")
    graph.require(
        graph.shapes(model.graph.output) == SOURCE_OUTPUT_SHAPES, f"outputs {graph.shapes(model.graph.output)}"
    )

    cut_at_raw_heads(model)
    model = graph.fold_static_controls(model, INPUT, INPUT_SHAPE)

    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    graph.require(graph.shapes(model.graph.output) == OUTPUT_SHAPES, "unexpected raw-head shapes")

    path = output_dir / "yolox_x_heads.onnx"
    onnx.save(model, path)

    return path


def cut_at_raw_heads(model: onnx.ModelProto) -> None:
    """Make the nine prediction convolutions the model's only outputs, named and ordered as OUTPUT_SHAPES."""
    # Prediction weights are stable upstream names. Derive their Conv outputs instead of guessing node indices.
    for name, weight in HEADS.items():
        candidates = [node for node in model.graph.node if node.op_type == "Conv" and node.input[1] == weight]
        graph.require(len(candidates) == 1, f"expected one prediction Conv using {weight}")
        graph.rename_value(model, candidates[0].output[0], name)

    del model.graph.output[:]
    model.graph.output.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in OUTPUT_SHAPES.items()
    )
    graph.prune(model)
    del model.graph.value_info[:]
