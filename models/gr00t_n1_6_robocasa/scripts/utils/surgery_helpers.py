"""Save the graph that surgery.py exports for GR00T N1.6's action expert, whose weights pass ONNX's 2 GB limit."""

from __future__ import annotations

from pathlib import Path


def save_export(exported: Path, path: Path, weights_file: str) -> None:
    """Write a graph that torch exported with one file per weight as path, with one weights_file beside it.

    onnxsim cannot read a graph of this size. Only the constants are left to fold, which torch writes as nodes.
    """
    import onnx

    model = onnx.load(exported)
    for node in [node for node in model.graph.node if node.op_type == "Constant"]:
        (value,) = node.attribute
        value.t.name = node.output[0]
        model.graph.initializer.append(value.t)
        model.graph.node.remove(node)
    onnx.save(model, path, save_as_external_data=True, location=weights_file)

    # From the path, the checker finds the weights beside the graph.
    onnx.checker.check_model(str(path))
