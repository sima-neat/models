"""Cut YOLO26s-pose at its raw one-to-one Pose heads, before the in-graph box and keypoint decode and TopK.

convert.py calls prepare_model on the checked export and publishes the graph it writes. compile.py and the baseline
import the interface constants.
"""

from __future__ import annotations

from pathlib import Path

import onnx
from utils import surgery_helpers as graph

IMAGE_SIZE = 640
CLASS_COUNT = 1
KEYPOINT_CHANNELS = 17 * 3
QUERY_COUNT = 300
STRIDES = (8, 16, 32)

INPUT = "images"
INPUT_SHAPE = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
SOURCE_OUTPUT_SHAPES = {"output0": [1, QUERY_COUNT, 6 + KEYPOINT_CHANNELS]}
# Box side distances (cv2), person logits (cv3), then keypoints (cv4_kpts), each from P3 to P5. Every head tensor
# is the output of the last convolution in its one-to-one Pose branch.
BRANCHES = {
    "bbox": ("one2one_cv2.{level}/one2one_cv2.{level}.2", 4),
    "class_logit": ("one2one_cv3.{level}/one2one_cv3.{level}.2", CLASS_COUNT),
    "keypoint": ("one2one_cv4_kpts.{level}", KEYPOINT_CHANNELS),
}
HEADS = {
    f"{name}_{level}": f"/model.23/{branch.format(level=level)}/Conv_output_0"
    for name, (branch, _) in BRANCHES.items()
    for level in range(len(STRIDES))
}
OUTPUT_SHAPES = {
    f"{name}_{level}": [1, channels, IMAGE_SIZE // stride, IMAGE_SIZE // stride]
    for name, (_, channels) in BRANCHES.items()
    for level, stride in enumerate(STRIDES)
}
OUTPUTS = list(OUTPUT_SHAPES)


def prepare_model(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    model = onnx.load(source)
    onnx.checker.check_model(model)
    graph.require(graph.shapes(model.graph.input) == {INPUT: INPUT_SHAPE}, f"inputs {graph.shapes(model.graph.input)}")
    graph.require(
        graph.shapes(model.graph.output) == SOURCE_OUTPUT_SHAPES, f"outputs {graph.shapes(model.graph.output)}"
    )

    cut_at_raw_heads(model)
    model = graph.finalize_graph(model)

    path = output_dir / "yolo26s_pose_heads.onnx"
    onnx.save(model, path)

    return path


def cut_at_raw_heads(model: onnx.ModelProto) -> None:
    """Return the nine head convolutions under their OUTPUTS names, and drop the decode and TopK behind them.

    Neat's YoloV26Pose decoder reads these heads.
    """
    producers = {name: node for node in model.graph.node for name in node.output}
    for name, head in HEADS.items():
        graph.require(head in producers and producers[head].op_type == "Conv", f"no Conv produces {head}")
        graph.rename_value(model, head, name)

    del model.graph.output[:]
    model.graph.output.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in OUTPUT_SHAPES.items()
    )
    graph.prune(model)
