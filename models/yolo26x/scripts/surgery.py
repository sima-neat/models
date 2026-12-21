"""Cut YOLO26x at its raw one-to-one Detect heads, before the in-graph box decode and TopK.

convert.py calls prepare_model on the checked export. compile.py and baseline_accuracy.py read the interface
constants. Neat's YoloV26 box decoder replaces the steps the cut removes.
"""

from __future__ import annotations

from pathlib import Path

import onnx
from utils import surgery_helpers as graph

IMAGE_SIZE = 640
CLASS_COUNT = 80
QUERY_COUNT = 300
STRIDES = (8, 16, 32)

INPUT = "images"
INPUT_SHAPE = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
SOURCE_OUTPUT_SHAPES = {"output0": [1, QUERY_COUNT, 6]}
# Box side distances (cv2), then class logits (cv3), each from P3 to P5. Every head tensor is the
# output of the last convolution in its one-to-one Detect branch.
HEADS = {
    f"{name}_{level}": f"/model.23/one2one_{branch}.{level}/one2one_{branch}.{level}.2/Conv_output_0"
    for name, branch in (("bbox", "cv2"), ("class_logit", "cv3"))
    for level in range(len(STRIDES))
}
OUTPUT_SHAPES = {
    f"{name}_{level}": [1, channels, IMAGE_SIZE // stride, IMAGE_SIZE // stride]
    for name, channels in (("bbox", 4), ("class_logit", CLASS_COUNT))
    for level, stride in enumerate(STRIDES)
}
OUTPUTS = list(OUTPUT_SHAPES)


def prepare_model(source: Path, output_dir: Path) -> Path:
    """Write the checked export, cut at its six raw heads, to output_dir and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)

    model = onnx.load(source)
    onnx.checker.check_model(model)
    graph.require(graph.shapes(model.graph.input) == {INPUT: INPUT_SHAPE}, f"inputs {graph.shapes(model.graph.input)}")
    graph.require(
        graph.shapes(model.graph.output) == SOURCE_OUTPUT_SHAPES, f"outputs {graph.shapes(model.graph.output)}"
    )

    cut_at_raw_heads(model)

    # convert.py folds the export with onnxsim, so the kept graph must hold no static-value computation.
    unfolded = sorted({node.op_type for node in model.graph.node} & {"Constant", "Shape"})
    graph.require(not unfolded, f"heads still depend on {unfolded} nodes; fold the source with onnxsim first")

    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)

    path = output_dir / "yolo26x_heads.onnx"
    onnx.save(model, path)

    return path


def cut_at_raw_heads(model: onnx.ModelProto) -> None:
    """Make the six head convolutions the model's only outputs, named and ordered as OUTPUT_SHAPES."""
    producers = {name: node for node in model.graph.node for name in node.output}
    for name, head in HEADS.items():
        graph.require(head in producers and producers[head].op_type == "Conv", f"no Conv produces {head}")
        graph.rename_value(model, head, name)

    del model.graph.output[:]
    model.graph.output.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in OUTPUT_SHAPES.items()
    )
    graph.prune(model)
