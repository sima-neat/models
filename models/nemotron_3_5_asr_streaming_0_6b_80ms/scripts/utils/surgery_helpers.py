"""Join, simplify, deduplicate and validate the ONNX graphs surgery.py exports for Nemotron 3.5 ASR Streaming.

surgery.py names the parts, the tensors that connect them, and the shared attention_bias input.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import onnx
from model_registry.dependencies import require_onnx_opset_version
from model_utils.onnx_graph import shapes as value_shapes
from onnx import compose, helper, numpy_helper


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported Nemotron checkpoint: {message}")


def empty_model_like(part: onnx.ModelProto, name: str) -> onnx.ModelProto:
    """A model without nodes that declares the opset and IR version of an exported part."""
    graph = helper.make_graph([], name, [], [])
    return helper.make_model(graph, opset_imports=list(part.opset_import), ir_version=part.ir_version)


def append_part(
    destination: onnx.ModelProto, part: onnx.ModelProto, prefix: str, renames: dict[str, str]
) -> onnx.GraphProto:
    """Add a part's nodes, weights and value infos to `destination` in place and return the part's renamed graph.

    Every name of the part gets `prefix`. `renames` then maps a prefixed tensor name to the name it has in
    `destination`, which connects the part to a tensor an earlier part produced or to a shared graph input. Each
    input no earlier part produces becomes a graph input once. The caller declares the graph outputs.
    """
    graph = compose.add_prefix(part, prefix).graph
    for node in graph.node:
        for names in (node.input, node.output):
            for index, name in enumerate(names):
                names[index] = renames.get(name, name)

    for values in (graph.input, graph.output, graph.value_info):
        for value in values:
            value.name = renames.get(value.name, value.name)

    destination.graph.node.extend(graph.node)
    destination.graph.initializer.extend(graph.initializer)
    destination.graph.value_info.extend(graph.value_info)

    produced = {name for node in destination.graph.node for name in node.output}
    known = {value.name for value in destination.graph.input}
    destination.graph.input.extend(value for value in graph.input if value.name not in produced | known)
    destination.graph.value_info.extend(graph.output)

    return graph


def simplify_part(path: Path, label: str) -> onnx.ModelProto:
    """Load an exported ONNX part from `path`, fold constants with onnxsim, and validate it."""
    from onnxsim import simplify

    part, valid = simplify(onnx.load(path))
    if not valid:
        raise RuntimeError(f"onnxsim could not validate the simplified export of {label}")

    return part


def duplicate_slice_transposes(encoder: onnx.ModelProto, input_name: str) -> tuple[dict[str, str], set[str]]:
    """Find duplicate Slice -> Transpose preparations of `input_name` with identical constants and permutation.

    Returns (aliases, removed), mapping each duplicate Transpose output to the first kept output and listing
    every Slice and Transpose output that can be pruned.
    """
    constants = {tensor.name: tensor for tensor in encoder.graph.initializer}
    producers = {name: node for node in encoder.graph.node for name in node.output}
    kept: dict[tuple, str] = {}
    aliases: dict[str, str] = {}
    removed: set[str] = set()

    for node in encoder.graph.node:
        sliced = producers.get(node.input[0]) if node.op_type == "Transpose" else None
        if sliced is None or sliced.op_type != "Slice" or sliced.input[0] != input_name:
            continue

        arrays = [numpy_helper.to_array(constants[name]) for name in sliced.input[1:]]
        permutation = tuple(next(item.ints for item in node.attribute if item.name == "perm"))
        signature = (permutation, *((array.dtype.str, array.shape, array.tobytes()) for array in arrays))

        if signature in kept:
            aliases[node.output[0]] = kept[signature]
            removed.update((node.output[0], sliced.output[0]))
        else:
            kept[signature] = node.output[0]

    return aliases, removed


def rewire_and_prune(encoder: onnx.ModelProto, aliases: dict[str, str], removed: set[str]) -> None:
    """Remove nodes producing any tensor in `removed` and rewrite remaining node inputs through `aliases` in place."""
    nodes = [node for node in encoder.graph.node if node.output[0] not in removed]
    for node in nodes:
        for index, name in enumerate(node.input):
            node.input[index] = aliases.get(name, name)

    encoder.graph.ClearField("node")
    encoder.graph.node.extend(nodes)


def graph_interface(path: Path) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
    """A written graph's input and output shapes by name, in graph order."""
    graph = onnx.load(path, load_external_data=False).graph

    def as_tuples(values: Any) -> dict[str, tuple[int, ...]]:
        return {name: tuple(dims) for name, dims in value_shapes(values).items()}

    return as_tuples(graph.input), as_tuples(graph.output)


def validate_graph(path: Path, inputs: dict[str, tuple[int, ...]], outputs: dict[str, tuple[int, ...]]) -> None:
    """Require a written graph to pass the ONNX checker at the shared opset with exactly this interface."""
    onnx.checker.check_model(str(path))
    require_onnx_opset_version(onnx.load(path, load_external_data=False))
    found_inputs, found_outputs = graph_interface(path)
    for kind, found, expected in (("inputs", found_inputs, inputs), ("outputs", found_outputs, outputs)):
        if list(found.items()) != list(expected.items()):
            raise ValueError(f"{path.name} {kind} are {found}, expected {expected}")
