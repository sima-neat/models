"""Give the converted ArcFace graph the interface the package ships: input `image`, output `embedding`, batch 1.

The pack's export names its tensors after PyTorch's trace (input.1, 683) and leaves the batch axis symbolic. The
surgery renames them and fixes the batch to one, and changes no node or weight. A rewrite the compiler needs,
such as a PReLU decomposition, belongs here too.
"""

from __future__ import annotations

from pathlib import Path

import onnx

CROP = 112
EMBEDDING_SIZE = 512

INPUT = "image"
INPUT_SHAPE = [1, 3, CROP, CROP]
OUTPUT = "embedding"
OUTPUT_SHAPE = [1, EMBEDDING_SIZE]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported ArcFace graph: {message}")


def _shape(value: onnx.ValueInfoProto) -> list[int | None]:
    """The tensor's dimensions, None for a symbolic one."""
    return [dimension.dim_value or None for dimension in value.type.tensor_type.shape.dim]


def _rename_value(model: onnx.ModelProto, old: str, new: str) -> None:
    for node in model.graph.node:
        for values in (node.input, node.output):
            for index, value in enumerate(values):
                if value == old:
                    values[index] = new


def _declare(value: onnx.ValueInfoProto, name: str, shape: list[int]) -> None:
    """Name the graph's public tensor and fix its batch axis to one."""
    _require(value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT, f"{value.name} is not float32")
    found = _shape(value)
    _require(found[1:] == shape[1:] and found[0] in (None, 1), f"{value.name} has shape {found}")
    value.CopyFrom(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape))


def prepare_model(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = onnx.load(source)
    onnx.checker.check_model(model)
    _require(len(model.graph.input) == 1, f"{len(model.graph.input)} inputs")
    _require(len(model.graph.output) == 1, f"{len(model.graph.output)} outputs")
    (source_input,), (source_output,) = model.graph.input, model.graph.output
    for value, name, shape in ((source_input, INPUT, INPUT_SHAPE), (source_output, OUTPUT, OUTPUT_SHAPE)):
        _rename_value(model, value.name, name)
        _declare(value, name, shape)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    path = output_dir / "arcface_w600k_r50.onnx"
    onnx.save(model, path)
    return path
