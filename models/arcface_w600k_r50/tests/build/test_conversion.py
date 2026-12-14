"""Checks of the conversion's guards, and of the converted file when Vulcan Model Convert gives one."""

from __future__ import annotations

import zipfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version

OPSET = onnx_opset_version()


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


def _interface_model(converter: ModuleType, opset: int = OPSET, names: list[str] | None = None) -> onnx.ModelProto:
    """A one-node graph with the pack's interface: a symbolic batch in, a fixed embedding out. `names` renames
    the input and the output, in that order, and keeps the graph valid."""
    helper = onnx.helper
    input_name, output_name = names or list(converter.INTERFACE)
    values = [
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [dim or "batch" for dim in shape])
        for name, shape in zip((input_name, output_name), converter.INTERFACE.values())
    ]
    node = helper.make_node(
        "Constant", [], [output_name],
        value=helper.make_tensor(output_name, onnx.TensorProto.FLOAT, [1, 512], np.zeros(512, np.float32)),
    )  # fmt: skip
    graph = helper.make_graph([node], "fixture", values[:1], values[1:])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


def test_source_must_be_the_pinned_pack(converter: ModuleType, declared_source: dict) -> None:
    converter.validate_source(declared_source)
    with pytest.raises(ValueError, match="buffalo_l.zip"):
        converter.validate_source({"type": "file", "uri": "hf://models/deepinsight/insightface@main/buffalo_s.zip"})


def test_extraction_requires_the_recognition_model(tmp_path: Path, converter: ModuleType) -> None:
    pack = tmp_path / "buffalo_l.zip"
    with zipfile.ZipFile(pack, "w") as archive:
        archive.writestr("det_10g.onnx", b"detector")
        archive.writestr("w600k_r50.onnx", b"recognizer")

    assert converter.extract_member(pack, tmp_path / "out.onnx").read_bytes() == b"recognizer"

    with zipfile.ZipFile(pack, "w") as archive:
        archive.writestr("det_10g.onnx", b"detector")
    with pytest.raises(ValueError, match="holds no w600k_r50.onnx"):
        converter.extract_member(pack, tmp_path / "missing.onnx")


@pytest.mark.parametrize("case", ["valid", "opset", "order", "dtype", "shape", "batch"])
def test_fixed_onnx_interface(tmp_path: Path, case: str, converter: ModuleType) -> None:
    names = list(reversed(converter.INTERFACE)) if case == "order" else None
    model = _interface_model(converter, OPSET + 1 if case == "opset" else OPSET, names)
    if case == "dtype":
        model.graph.input[0].type.tensor_type.elem_type = onnx.TensorProto.DOUBLE
    elif case == "shape":
        model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 128
    elif case == "batch":
        # The pack leaves the batch symbolic; a fixed batch of 2 is another model.
        model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 2
    path = tmp_path / "model.onnx"
    onnx.save(model, path)

    if case == "valid":
        converter.validate_export(path)
    else:
        with pytest.raises(ValueError):
            converter.validate_export(path)


@pytest.mark.parametrize("case", ["valid", "shape", "nan", "drift"])
def test_embedding_agreement(case: str, converter: ModuleType) -> None:
    expected = np.random.RandomState(0).normal(0, 1, (1, 512)).astype(np.float32)
    actual = expected + 1e-6
    error, match = ValueError, "Unexpected or non-finite"
    if case == "shape":
        actual = actual[:, :-1]
    elif case == "nan":
        actual[0, 0] = np.nan
    elif case == "drift":
        actual[0, 0] += 1e-2
        error, match = AssertionError, "embedding"
    else:
        converter.compare_embeddings(expected, actual)
        return
    with pytest.raises(error, match=match):
        converter.compare_embeddings(expected, actual)


def test_upgrade_keeps_the_graph_and_raises_the_opset(tmp_path: Path, converter: ModuleType) -> None:
    source = tmp_path / "source.onnx"
    onnx.save(_interface_model(converter, opset=11), source)

    converter.upgrade_opset(source, tmp_path / "model.onnx")

    upgraded = onnx.load(tmp_path / "model.onnx")
    assert [(entry.domain, entry.version) for entry in upgraded.opset_import] == [("", OPSET)]
    assert [node.op_type for node in upgraded.graph.node] == ["Constant"]
    converter.validate_export(tmp_path / "model.onnx")


def test_converted_model_has_the_pack_interface_at_the_registry_opset(converted: Path, converter: ModuleType) -> None:
    converter.validate_export(converted)
    model = onnx.load(converted, load_external_data=False)
    operators = {node.op_type for node in model.graph.node}
    # IResNet-50: convolutions with PReLU and batch normalization, residual adds, and one linear layer.
    assert operators == {"Conv", "PRelu", "BatchNormalization", "Add", "Flatten", "Gemm"}


def test_converted_model_embeds_a_seeded_crop(converted: Path, converter: ModuleType) -> None:
    ort = pytest.importorskip("onnxruntime")
    (input_name, output_name) = converter.INTERFACE
    sample = np.random.RandomState(0).uniform(-1, 1, (1, 3, 112, 112)).astype(np.float32)

    (embedding,) = ort.InferenceSession(str(converted), providers=["CPUExecutionProvider"]).run(
        [output_name], {input_name: sample}
    )

    assert embedding.shape == (1, 512) and np.isfinite(embedding).all()
    # The graph ends in a batch normalization, not a normalization to unit length.
    assert not np.isclose(np.linalg.norm(embedding), 1.0)
