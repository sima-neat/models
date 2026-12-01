"""Export one PyTorch module of Nemotron to ONNX, and join exported parts into one graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import onnx
from model_registry.dependencies import onnx_opset_version
from onnx import compose, helper


def export_part(module: Any, arguments: tuple, inputs: list[str], outputs: list[str], path: Path) -> onnx.ModelProto:
    """Export one module to `path` and return its simplified model, with every shape static."""
    import torch
    from onnxsim import simplify

    module.eval()
    with torch.inference_mode():
        torch.onnx.export(
            module,
            arguments,
            str(path),
            input_names=inputs,
            output_names=outputs,
            opset_version=onnx_opset_version(),
            dynamo=False,
            do_constant_folding=True,
        )
    model, valid = simplify(onnx.load(path))
    if not valid:
        raise RuntimeError(f"onnxsim could not validate the simplified export of {type(module).__name__}")
    return model


def empty_model_like(part: onnx.ModelProto, name: str) -> onnx.ModelProto:
    """A model without nodes that declares the opset and IR version of an exported part."""
    graph = helper.make_graph([], name, [], [])
    return helper.make_model(graph, opset_imports=list(part.opset_import), ir_version=part.ir_version)


def append_graph(
    destination: onnx.ModelProto, part: onnx.ModelProto, prefix: str, renames: dict[str, str]
) -> onnx.GraphProto:
    """Add a part's nodes, weights and value infos to `destination` and return the part's renamed graph.

    Every name of the part gets `prefix`. `renames` then maps a prefixed tensor name to the name it has in
    `destination`, which connects the part to a tensor an earlier part produced or to a shared graph input.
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
    return graph
