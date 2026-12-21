"""Cut YOLOv8m-seg at its raw Segment heads and prototypes, before the in-graph DFL, box decode and class sigmoid.

convert.py calls prepare_model on the checked export. compile.py and baseline_accuracy.py read the interface
constants. Neat's YoloV8Seg box decoder replaces the steps the cut removes.
"""

from __future__ import annotations

from pathlib import Path

import onnx
from utils import surgery_helpers as graph

IMAGE_SIZE = 640
CLASS_COUNT = 80
# Each box edge is a distribution over REG_MAX bins (distribution focal loss).
REG_MAX = 16
MASK_CHANNELS = 32
PROTO_SIZE = IMAGE_SIZE // 4
STRIDES = (8, 16, 32)
ANCHOR_COUNT = sum((IMAGE_SIZE // stride) ** 2 for stride in STRIDES)

INPUT = "images"
INPUT_SHAPE = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
PROTO = "output1"
SOURCE_OUTPUT_SHAPES = {
    "output0": [1, 4 + CLASS_COUNT + MASK_CHANNELS, ANCHOR_COUNT],
    PROTO: [1, MASK_CHANNELS, PROTO_SIZE, PROTO_SIZE],
}
# Box distributions (cv2), class logits (cv3), then mask coefficients (cv4), each from P3 to P5. Every head tensor
# is the output of the last convolution in its Segment branch.
BRANCHES = {"bbox": ("cv2", 4 * REG_MAX), "class_logit": ("cv3", CLASS_COUNT), "mask_coeff": ("cv4", MASK_CHANNELS)}
HEADS = {
    f"{name}_{level}": f"/model.22/{branch}.{level}/{branch}.{level}.2/Conv_output_0"
    for name, (branch, _) in BRANCHES.items()
    for level in range(len(STRIDES))
}
OUTPUT_SHAPES = {
    **{
        f"{name}_{level}": [1, channels, IMAGE_SIZE // stride, IMAGE_SIZE // stride]
        for name, (_, channels) in BRANCHES.items()
        for level, stride in enumerate(STRIDES)
    },
    "mask_proto": SOURCE_OUTPUT_SHAPES[PROTO],
}
OUTPUTS = list(OUTPUT_SHAPES)


def prepare_model(source: Path, output_dir: Path) -> Path:
    """Write the checked export, cut at its nine raw heads and its prototypes, to output_dir and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)

    model = onnx.load(source)
    onnx.checker.check_model(model)
    graph.require(graph.shapes(model.graph.input) == {INPUT: INPUT_SHAPE}, f"inputs {graph.shapes(model.graph.input)}")
    graph.require(
        graph.shapes(model.graph.output) == SOURCE_OUTPUT_SHAPES, f"outputs {graph.shapes(model.graph.output)}"
    )

    cut_at_raw_heads(model)
    model = graph.fold_constants(model, INPUT, INPUT_SHAPE)
    model = graph.finalize_graph(model)

    path = output_dir / "yolov8m_seg_heads.onnx"
    onnx.save(model, path)

    return path


def cut_at_raw_heads(model: onnx.ModelProto) -> None:
    """Make the nine head convolutions and the prototypes the only outputs, named and ordered as OUTPUT_SHAPES."""
    producers = {name: node for node in model.graph.node for name in node.output}
    for name, head in HEADS.items():
        graph.require(head in producers and producers[head].op_type == "Conv", f"no Conv produces {head}")
        graph.rename_value(model, head, name)

    # The exported prototype output is already raw: the SiLU (Mul) closing the Proto module.
    graph.require(PROTO in producers and producers[PROTO].op_type == "Mul", f"no SiLU Mul produces {PROTO}")
    graph.rename_value(model, PROTO, "mask_proto")

    del model.graph.output[:]
    model.graph.output.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in OUTPUT_SHAPES.items()
    )
    graph.prune(model)
