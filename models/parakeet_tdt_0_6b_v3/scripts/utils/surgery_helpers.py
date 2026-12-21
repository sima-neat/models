"""Join, simplify, check and validate the ONNX graphs surgery.py exports for Parakeet TDT 0.6B v3.

surgery.py names the parts, their connections and the expected interface. ONNX is imported where it is used, so
importing surgery.py needs neither it nor PyTorch.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from model_registry.dependencies import require_onnx_opset_version


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported Parakeet TDT 0.6B v3 source: {message}")


def empty_model(name: str, opset_version: int, ir_version: int) -> Any:
    """An empty ONNX model declaring the shared opset and IR version."""
    from onnx import helper

    return helper.make_model(
        helper.make_graph([], name, [], []),
        opset_imports=[helper.make_opsetid("", opset_version)],
        ir_version=ir_version,
    )


def simplify_part(path: Path, label: str, ir_version: int) -> Any:
    """Load an exported ONNX part from `path`, set its IR version, fold constants with onnxsim, and validate it."""
    import onnx
    from onnxsim import simplify

    part = onnx.load(path)
    part.ir_version = ir_version
    part, valid = simplify(part)
    if not valid:
        raise RuntimeError(f"onnxsim could not validate the simplified export of {label}")

    return part


def append_part(
    model: Any, part: Any, prefix: str, connections: dict[str, str], *, inputs: Sequence[str], output: str
) -> str:
    """Add one exported part to `model` in place and return the name of the part's only output.

    Every tensor of the part gets the prefix, so two parts never share a name. `connections` then maps a
    prefixed input or output to the tensor of `model` it stands for. A part input named in `inputs` becomes an input
    of `model` once, and a part output named `output` becomes its output.
    """
    from onnx import compose

    graph = compose.add_prefix(part, prefix).graph
    for node in graph.node:
        for names in (node.input, node.output):
            for index, name in enumerate(names):
                names[index] = connections.get(name, name)

    for values in (graph.input, graph.output, graph.value_info):
        for value in values:
            value.name = connections.get(value.name, value.name)

    model.graph.node.extend(graph.node)
    model.graph.initializer.extend(graph.initializer)
    model.graph.value_info.extend(graph.value_info)

    declared = {value.name for value in model.graph.input}
    model.graph.input.extend(value for value in graph.input if value.name in inputs and value.name not in declared)
    (produced,) = graph.output
    (model.graph.output if produced.name == output else model.graph.value_info).append(produced)

    return produced.name


def validate_graph(path: Path, inputs: dict[str, list[int]], outputs: dict[str, list[int]]) -> None:
    """Check one written graph: its opset, its input and output names in order with their static shapes, and
    ONNX's own checks."""
    import onnx

    model = onnx.load(path, load_external_data=False)
    require_onnx_opset_version(model)
    for kind, values, expected in (("inputs", model.graph.input, inputs), ("outputs", model.graph.output, outputs)):
        found = {value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim] for value in values}
        require(
            list(found.items()) == list(expected.items()), f"{path.name} has the {kind} {found}, expected {expected}"
        )

    # The checker reads a model above 2 GiB only from its path.
    onnx.checker.check_model(str(path))
