"""Cut the exported FCN-HRNet graph back to the decode head's 128x128 logits, before their resize to the input."""

from __future__ import annotations

from pathlib import Path

import onnx
from model_utils.onnx_graph import finalize_graph, prune, rename_value, shapes
from onnx import helper

INPUT = "image"
OUTPUT = "logits"
IMAGE_SIZE = 512
CLASS_COUNT = 150
INPUT_SHAPE = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
# convert.py exports MMSegmentation's inference forward, which resizes the logits to the 512x512 input.
EXPORT_OUTPUT_SHAPE = [1, CLASS_COUNT, IMAGE_SIZE, IMAGE_SIZE]
OUTPUT_SHAPE = [1, CLASS_COUNT, IMAGE_SIZE // 4, IMAGE_SIZE // 4]


def prepare_model(source: Path, output_dir: Path) -> Path:
    """Write the checked export without its final Resize to output_dir and return the file's path."""
    model = onnx.shape_inference.infer_shapes(onnx.load(source), strict_mode=True)
    onnx.checker.check_model(model)
    graph = model.graph
    initializers = {value.name for value in graph.initializer}
    inputs = [value for value in graph.input if value.name not in initializers]
    _require(shapes(inputs) == {INPUT: INPUT_SHAPE}, f"inputs {shapes(inputs)}")
    _require(shapes(graph.output) == {OUTPUT: EXPORT_OUTPUT_SHAPE}, f"outputs {shapes(graph.output)}")

    model = finalize_graph(remove_final_resize(model))
    _require(shapes(model.graph.output) == {OUTPUT: OUTPUT_SHAPE}, "unexpected logits shape after the cut")

    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "model.onnx"
    onnx.save(model, output)

    return output


def remove_final_resize(model: onnx.ModelProto) -> onnx.ModelProto:
    """Make the decode head's 128x128 logits the graph output in place of their resize, editing model in place."""
    graph = model.graph
    finals = [index for index, node in enumerate(graph.node) if OUTPUT in node.output]
    _require(len(finals) == 1 and graph.node[finals[0]].op_type == "Resize", "the logits do not come from one Resize")

    resize = graph.node[finals[0]]
    modes = {attribute.name: attribute.s.decode() for attribute in resize.attribute if attribute.s}
    _require(
        modes.get("mode") == "linear" and modes.get("coordinate_transformation_mode") == "half_pixel",
        f"the final Resize is {modes}",
    )

    head = resize.input[0]
    _require(shapes(graph.value_info).get(head) == OUTPUT_SHAPE, f"the final Resize reads {head}")
    readers = [node.op_type for node in graph.node if head in node.input]
    _require(readers == ["Resize"], f"the decode head's logits also feed {readers}")

    # Neat's decode resizes the logits to its output size, so a 512x512 copy would only make the MPK's output 16 times
    # larger.
    del graph.node[finals[0]]
    rename_value(model, head, OUTPUT)
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info(OUTPUT, onnx.TensorProto.FLOAT, OUTPUT_SHAPE))
    # Drops the Resize's scales, which nothing else reads.
    prune(model)

    return model


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported FCN-HRNet graph: {message}")
