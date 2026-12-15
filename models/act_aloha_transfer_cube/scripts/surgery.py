"""Give the ACT ALOHA transfer-cube graph channels-last pixel input and rank-4 tensors for the compiler.

convert.py exports LeRobot's pipeline from an NCHW image in [0, 1] and a (1, 14) state to a (1, 100, 14) action chunk.
The rewrites keep every number of that computation:

- image: the package takes the camera frame as it comes, channels last with pixel values 0 to 255. A Transpose
  feeds the exported graph, and the image normalization's two constants take the factor 255:
  (x / 255 - mean) / s == (x - 255 mean) / (255 s).
- state and actions: the MLA's tensors are rank 4, so the state enters as (1, 1, 1, 14) and the actions leave as
  (1, 1, 100, 14), each through a Reshape.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

SOURCE_INPUTS = {"image": [1, 3, 480, 640], "state": [1, 14]}
SOURCE_OUTPUTS = {"actions": [1, 100, 14]}
INPUTS = {"image": [1, 480, 640, 3], "state": [1, 1, 1, 14]}
OUTPUTS = {"actions": [1, 1, 100, 14]}
PIXEL_MAX = 255.0


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported ACT graph: {message}")


def _shape(value) -> list[int]:
    return [dimension.dim_value for dimension in value.type.tensor_type.shape.dim]


def _consumers(graph, name: str) -> list:
    return [node for node in graph.node if name in node.input]


def _initializer(graph, name: str):
    found = [tensor for tensor in graph.initializer if tensor.name == name]
    _require(len(found) == 1, f"{name} is not one initializer")
    return found[0]


def scale_image_normalization(graph) -> None:
    """Fold the 0-255 pixel range into the Sub and Div that normalize the image."""
    (subtract,) = _consumers(graph, "image")
    _require(subtract.op_type == "Sub" and subtract.input[0] == "image", "the image does not enter a Sub")
    (divide,) = _consumers(graph, subtract.output[0])
    _require(divide.op_type == "Div" and divide.input[0] == subtract.output[0], "the Sub does not feed a Div")
    for node in (subtract, divide):
        tensor = _initializer(graph, node.input[1])
        value = numpy_helper.to_array(tensor)
        _require(value.shape == (3, 1, 1), f"{tensor.name} is not a per-channel constant")
        _require(len(_consumers(graph, tensor.name)) == 1, f"{tensor.name} is shared")
        tensor.CopyFrom(numpy_helper.from_array((value * np.float32(PIXEL_MAX)).astype(np.float32), tensor.name))


def _replace_input(graph, name: str, shape: list[int], node) -> None:
    """Rename the exported input, give the graph a new input of this shape, and feed the old one through node."""
    (value,) = [value for value in graph.input if value.name == name]
    exported = f"{name}_exported"
    for consumer in _consumers(graph, name):
        consumer.input[:] = [exported if item == name else item for item in consumer.input]
    value.CopyFrom(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape))
    node.output[:] = [exported]
    graph.node.insert(0, node)


def _reshape_constant(graph, name: str, shape: list[int]) -> str:
    graph.initializer.append(numpy_helper.from_array(np.array(shape, dtype=np.int64), name))
    return name


def prepare_model(source: Path, output_dir: Path) -> Path:
    """Write the compiler's graph of the single component and return its path."""
    model = onnx.load(source)
    graph = model.graph
    _require({value.name: _shape(value) for value in graph.input} == SOURCE_INPUTS, "unexpected inputs")
    _require({value.name: _shape(value) for value in graph.output} == SOURCE_OUTPUTS, "unexpected outputs")

    scale_image_normalization(graph)
    _replace_input(graph, "image", INPUTS["image"],
                   helper.make_node("Transpose", ["image"], [""], perm=[0, 3, 1, 2], name="image_to_nchw"))
    state_shape = _reshape_constant(graph, "state_shape", SOURCE_INPUTS["state"])
    _replace_input(graph, "state", INPUTS["state"],
                   helper.make_node("Reshape", ["state", state_shape], [""], name="state_to_rank2"))

    (output,) = graph.output
    (producer,) = [node for node in graph.node if "actions" in node.output]
    producer.output[:] = ["actions_rank3"]
    actions_shape = _reshape_constant(graph, "actions_shape", OUTPUTS["actions"])
    graph.node.append(
        helper.make_node("Reshape", ["actions_rank3", actions_shape], ["actions"], name="actions_to_rank4")
    )
    output.CopyFrom(helper.make_tensor_value_info("actions", onnx.TensorProto.FLOAT, OUTPUTS["actions"]))

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "model.onnx"
    onnx.save(model, path)
    onnx.checker.check_model(str(path), full_check=True)
    return path
