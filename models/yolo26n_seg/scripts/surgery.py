"""Cut YOLO26n-seg at its raw one-to-one Segment heads and mask prototypes for convert.py."""

from __future__ import annotations

from pathlib import Path

import onnx
from model_utils.onnx_graph import finalize_graph, prune, rename_value, shapes

IMAGE_SIZE = 640
CLASS_COUNT = 80
MASK_CHANNELS = 32
PROTO_SIZE = IMAGE_SIZE // 4
QUERY_COUNT = 300
STRIDES = (8, 16, 32)

INPUT = "images"
INPUT_SHAPE = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
PROTO = "output1"
SOURCE_OUTPUT_SHAPES = {
    "output0": [1, QUERY_COUNT, 6 + MASK_CHANNELS],
    PROTO: [1, MASK_CHANNELS, PROTO_SIZE, PROTO_SIZE],
}
# Box side distances (cv2), class logits (cv3), then mask coefficients (cv4), each from P3 to P5. Every head
# tensor is the output of the last convolution in its one-to-one Segment branch.
BRANCHES = {"bbox": ("cv2", 4), "class_logit": ("cv3", CLASS_COUNT), "mask_coeff": ("cv4", MASK_CHANNELS)}
HEADS = {
    f"{name}_{level}": f"/model.23/one2one_{branch}.{level}/one2one_{branch}.{level}.2/Conv_output_0"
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


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported YOLO26n-seg graph: {message}")


def prepare_model(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    model = onnx.load(source)
    onnx.checker.check_model(model)
    _require(shapes(model.graph.input) == {INPUT: INPUT_SHAPE}, f"inputs {shapes(model.graph.input)}")
    _require(shapes(model.graph.output) == SOURCE_OUTPUT_SHAPES, f"outputs {shapes(model.graph.output)}")

    cut_at_raw_heads(model)
    model = finalize_graph(model)

    path = output_dir / "yolo26n_seg_heads.onnx"
    onnx.save(model, path)

    return path


def cut_at_raw_heads(model: onnx.ModelProto) -> None:
    producers = {name: node for node in model.graph.node for name in node.output}
    for name, head in HEADS.items():
        _require(head in producers and producers[head].op_type == "Conv", f"no Conv produces {head}")
        rename_value(model, head, name)

    # The exported prototype output is already raw: the SiLU (Mul) closing the Proto module.
    _require(PROTO in producers and producers[PROTO].op_type == "Mul", f"no SiLU Mul produces {PROTO}")
    rename_value(model, PROTO, "mask_proto")

    del model.graph.output[:]
    model.graph.output.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in OUTPUT_SHAPES.items()
    )
    prune(model)
