"""Generic, compiler-free ONNX graph and export utilities shared by model conversion and compile scripts.

Hashed import-scoped into conversion and compile fingerprints (tools/model_registry/conversion.py and
fingerprints.py). Optional heavy dependencies (onnxsim and onnxruntime) are imported inside the functions
that need them so lean conversion and host test environments can import this module cleanly.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version
from onnx import helper, numpy_helper


def shapes(values: Iterable[onnx.ValueInfoProto]) -> dict[str, list[int]]:
    return {value.name: [dimension.dim_value for dimension in value.type.tensor_type.shape.dim] for value in values}


def rename_value(model: onnx.ModelProto, old: str, new: str) -> None:
    """Rename every node input and output reference from old to new in place."""
    for node in model.graph.node:
        for values in (node.input, node.output):
            for index, value in enumerate(values):
                if value == old:
                    values[index] = new


def prune(model: onnx.ModelProto) -> None:
    """Drop nodes and initializers that no longer reach a graph output, editing model in place."""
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


def finalize_graph(
    model: onnx.ModelProto, *, forbidden_ops: Collection[str] = ("Constant", "Shape")
) -> onnx.ModelProto:
    """Reject forbidden unfolded operators, infer strict shapes, and validate the finished ONNX model."""
    unfolded = sorted({node.op_type for node in model.graph.node} & set(forbidden_ops))
    if unfolded:
        raise ValueError(f"Graph still contains {unfolded} nodes after constant folding")

    del model.graph.value_info[:]
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(inferred, full_check=True)

    return inferred


def fold_constants(
    path: Path,
    input_shapes: Mapping[str, Sequence[int]] | None = None,
    *,
    perform_optimization: bool = False,
    skipped_optimizers: Sequence[str] | None = None,
) -> None:
    """Fold static constants in an ONNX file with onnxsim and save the folded graph back to path."""
    from onnxsim import simplify

    kwargs: dict[str, Any] = {"perform_optimization": perform_optimization}
    if input_shapes is not None:
        kwargs["overwrite_input_shapes"] = {name: list(dims) for name, dims in input_shapes.items()}
        kwargs["dynamic_input_shape"] = False
    if skipped_optimizers is not None:
        kwargs["skipped_optimizers"] = list(skipped_optimizers)

    model, valid = simplify(onnx.load(path), **kwargs)
    if not valid:
        raise RuntimeError(f"onnxsim could not validate the folded ONNX graph: {path.name}")

    onnx.save(model, path)


def validate_export(
    path: Path,
    inputs: Mapping[str, Sequence[int]],
    outputs: Mapping[str, Sequence[int]],
    *,
    check_opset: bool = True,
    dtype: int = onnx.TensorProto.FLOAT,
    forbidden_ops: Collection[str] = (),
) -> onnx.ModelProto:
    """Verify opset, exact input/output names and static shapes, dtype, self-contained weights, and forbidden ops."""
    model = onnx.load(path, load_external_data=False)
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")

    onnx.checker.check_model(model)
    if check_opset:
        require_onnx_opset_version(model)

    actual_inputs = [value.name for value in model.graph.input]
    actual_outputs = [value.name for value in model.graph.output]
    if actual_inputs != list(inputs) or actual_outputs != list(outputs):
        raise ValueError(
            f"Expected inputs {list(inputs)} and outputs {list(outputs)}, got {actual_inputs} and {actual_outputs}"
        )

    expected_dtype = onnx.TensorProto.DataType.Name(dtype)
    expected_shapes = {**inputs, **outputs}
    for value in (*model.graph.input, *model.graph.output):
        tensor = value.type.tensor_type
        actual_dtype = onnx.TensorProto.DataType.Name(tensor.elem_type)
        dims = tensor.shape.dim
        static = all(dimension.HasField("dim_value") for dimension in dims)
        actual_shape = [dimension.dim_value for dimension in dims] if static else None
        if tensor.elem_type != dtype or actual_shape != list(expected_shapes[value.name]):
            raise ValueError(
                f"Expected {expected_dtype} {list(expected_shapes[value.name])} for {value.name}, "
                f"got {actual_dtype} {actual_shape}"
            )

    if forbidden_ops:
        present = sorted({node.op_type for node in model.graph.node} & set(forbidden_ops))
        if present:
            raise ValueError(f"Export contains forbidden operators: {present}")

    return model


def open_session(graph: Path | str, *, intra_op_num_threads: int = 4, inter_op_num_threads: int | None = None) -> Any:
    """Open a CPU ONNX Runtime session with explicit thread settings."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = intra_op_num_threads
    if inter_op_num_threads is not None:
        options.inter_op_num_threads = inter_op_num_threads

    return ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])


def synthetic_input(seed: int, shape: Sequence[int]) -> np.ndarray:
    """Return one seeded standard-normal float32 array for numerical conversion checks."""
    return np.random.RandomState(seed).standard_normal(shape).astype(np.float32)


@dataclass
class GraphIndex:
    """Static shapes, dtypes, constants, producers, and readers indexed over one ONNX graph.

    A None entry in users[name] marks a graph output.
    """

    shapes: dict[str, list[int]]
    types: dict[str, int]
    constants: dict[str, np.ndarray]
    producers: dict[str, onnx.NodeProto]
    users: defaultdict[str, list[onnx.NodeProto | None]]

    def producer(self, value: str, op_type: str) -> onnx.NodeProto:
        node = self.producers.get(value)
        if node is None or node.op_type != op_type:
            raise ValueError(f"Expected {op_type} producing {value}")
        return node

    def sole_reader(self, node: onnx.NodeProto, op_type: str) -> onnx.NodeProto:
        readers = self.users[node.output[0]]
        if len(readers) != 1 or readers[0] is None or readers[0].op_type != op_type:
            raise ValueError(f"Expected {node.output[0]} to feed one {op_type}")
        return readers[0]


def index_graph(model: onnx.ModelProto) -> GraphIndex:
    """Build a GraphIndex of static shapes, dtypes, constants, producers, and readers for model."""
    value_shapes: dict[str, list[int]] = {}
    value_types: dict[str, int] = {}
    for value in (*model.graph.input, *model.graph.output, *model.graph.value_info):
        tensor = value.type.tensor_type
        value_types[value.name] = tensor.elem_type
        dims = tensor.shape.dim
        if all(dimension.HasField("dim_value") for dimension in dims):
            value_shapes[value.name] = [dimension.dim_value for dimension in dims]

    constants = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    producers: dict[str, onnx.NodeProto] = {}
    users: defaultdict[str, list[onnx.NodeProto | None]] = defaultdict(list)

    for node in model.graph.node:
        for name in node.output:
            producers[name] = node
        for name in node.input:
            users[name].append(node)
        if node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.name == "value":
                    constants[node.output[0]] = numpy_helper.to_array(helper.get_attribute_value(attribute))
                    break

    for value in model.graph.output:
        users[value.name].append(None)

    return GraphIndex(shapes=value_shapes, types=value_types, constants=constants, producers=producers, users=users)
