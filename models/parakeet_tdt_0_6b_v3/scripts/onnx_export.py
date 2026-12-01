"""Export one PyTorch module of Parakeet TDT 0.6B v3 to ONNX, and join exported parts into one graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from model_registry.dependencies import onnx_opset_version

# The ONNX IR version every exported part and the joined encoder declare.
IR_VERSION = 8


def export_part(module: Any, arguments: tuple, inputs: list[str], outputs: list[str], path: Path) -> Any:
    """Export one module at the shapes of its example arguments and fold its constants.

    The encoder is exported one part at a time, because one export of the whole encoder exceeds the 2 GiB an
    ONNX file holds without external data.
    """
    import onnx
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
    part = onnx.load(path)
    part.ir_version = IR_VERSION
    part, valid = simplify(part)
    if not valid:
        raise RuntimeError(f"onnxsim could not validate the simplified export of {type(module).__name__}")
    return part


def append_part(model: Any, part: Any, prefix: str, connections: dict[str, str]) -> Any:
    """Add one exported part to the joined model and return the part's graph, with its tensors renamed.

    Every tensor of the part gets the prefix, so two parts never share a name. `connections` then maps a
    prefixed input or output to the tensor of the joined model it stands for.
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
    return graph
