"""Give SlowFast R50 4x16 4D inputs and cut it at its class logits, before the head's softmax.

Each input stacks its clip's frames along the height: `slow` is (1, 3, 4*224, 224) and `fast` is (1, 3, 32*224, 224),
and a Reshape at the start of the graph restores the (1, 3, T, 224, 224) clips the 3D operators read. The inputs are
4D because PyNeat 0.6.2 cannot build a runner for an MPK whose inputs have five dimensions. The reshape moves no
data, since frame t's row h is already row t*224 + h.

The application ranks the 400 classes by logit, which ranks them as the softmax probabilities do. An INT8 output of
probabilities would round them in steps of about 1/255 of the largest one, so most classes would tie at zero and
their top-5 order would be arbitrary.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx

CLASSES = 400
CROP = 224
SLOW_INPUT = "slow"
FAST_INPUT = "fast"
CLIP_SHAPES = {SLOW_INPUT: [1, 3, 4, CROP, CROP], FAST_INPUT: [1, 3, 32, CROP, CROP]}
INPUT_SHAPES = {name: [1, 3, shape[2] * CROP, CROP] for name, shape in CLIP_SHAPES.items()}
SOURCE_OUTPUT_SHAPES = {"probabilities": [1, CLASSES]}
# The head's projection output: the Linear layer's logits on the pooled features, laid out (N, T, H, W, classes).
LOGITS = "/head/projection/Add_output_0"
OUTPUT = "logits"
OUTPUT_SHAPE = [1, CLASSES]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported SlowFast R50 4x16 graph: {message}")


def _shapes(values) -> dict[str, list[int]]:
    return {value.name: [dimension.dim_value for dimension in value.type.tensor_type.shape.dim] for value in values}


def _rename_value(model: onnx.ModelProto, old: str, new: str) -> None:
    for node in model.graph.node:
        for values in (node.input, node.output):
            for index, value in enumerate(values):
                if value == old:
                    values[index] = new


def _reshape(model: onnx.ModelProto, source: str, output: str, shape: list[int]) -> onnx.NodeProto:
    """A Reshape from source to output with shape held as an initializer."""
    target = f"{output}_shape"
    model.graph.initializer.append(onnx.numpy_helper.from_array(np.array(shape, np.int64), target))
    return onnx.helper.make_node("Reshape", [source, target], [output], name=f"{output}_reshape")


def _prune(model: onnx.ModelProto) -> None:
    """Drop nodes and initializers that no longer reach a graph output."""
    needed = {value.name for value in model.graph.output}
    kept = []
    for node in reversed(model.graph.node):
        if any(name in needed for name in node.output):
            kept.append(node)
            needed.update(node.input)
    del model.graph.node[:]
    model.graph.node.extend(reversed(kept))
    initializers = [value for value in model.graph.initializer if value.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)


def prepare_model(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = onnx.load(source)
    _require(_shapes(model.graph.input) == CLIP_SHAPES, f"inputs {_shapes(model.graph.input)}")
    _require(_shapes(model.graph.output) == SOURCE_OUTPUT_SHAPES, f"outputs {_shapes(model.graph.output)}")
    producers = {name: node for node in model.graph.node for name in node.output}
    consumers = [node.op_type for node in model.graph.node if LOGITS in node.input]
    _require(LOGITS in producers and producers[LOGITS].op_type == "Add", f"no Add produces {LOGITS}")
    _require(consumers == ["Softmax"], f"{LOGITS} feeds {consumers}, not the head's softmax alone")

    nodes = []
    for name, shape in CLIP_SHAPES.items():
        _rename_value(model, name, f"{name}_clip")
        nodes.append(_reshape(model, name, f"{name}_clip", shape))
    nodes.extend(model.graph.node)
    nodes.append(_reshape(model, LOGITS, OUTPUT, OUTPUT_SHAPE))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.input[:]
    model.graph.input.extend(
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in INPUT_SHAPES.items()
    )
    del model.graph.output[:]
    model.graph.output.append(onnx.helper.make_tensor_value_info(OUTPUT, onnx.TensorProto.FLOAT, OUTPUT_SHAPE))
    _prune(model)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    path = output_dir / "slowfast_r50_4x16_logits.onnx"
    onnx.save(model, path)
    return path
