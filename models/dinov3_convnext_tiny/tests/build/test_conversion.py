"""Checks of the conversion's source, the export interface, the comparison with the upstream network, and the
converted graph."""

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model as load_metadata

OPSET = onnx_opset_version()
MODEL_DIR = Path(__file__).resolve().parents[2]


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


@pytest.fixture
def convert_helpers(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("utils.convert_helpers")


@pytest.fixture
def surgery(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("surgery")


def interface_fixture(surgery: ModuleType, case: str) -> onnx.ModelProto:
    """A graph with the declared interface, or one broken in the named way; each output is a constant."""
    helper = onnx.helper
    shapes = {name: list(shape) for name, shape in surgery.INTERFACE.items()}
    names = list(shapes)
    if case == "names":
        names[2] = "last_hidden_state"
    elif case == "shape":
        shapes["patch_embeddings"][1] = surgery.PATCHES + 1
    values = [
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
        for name, shape in zip(names, shapes.values())
    ]
    if case == "dtype":
        values[1].type.tensor_type.elem_type = onnx.TensorProto.DOUBLE
    nodes = [
        helper.make_node(
            "Constant",
            [],
            [value.name],
            value=helper.make_tensor(value.name, onnx.TensorProto.FLOAT, shape, np.zeros(shape).ravel()),
        )
        for value, shape in zip(values[1:], list(shapes.values())[1:])
    ]
    graph = helper.make_graph(nodes, "fixture", values[:1], values[1:])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET + 1 if case == "opset" else OPSET)])


@pytest.mark.parametrize("case", ["valid", "opset", "names", "dtype", "shape"])
def test_fixed_onnx_interface(tmp_path: Path, case: str, surgery: ModuleType) -> None:
    path = tmp_path / "model.onnx"
    onnx.save(interface_fixture(surgery, case), path)
    inputs = {surgery.INPUT: surgery.INTERFACE[surgery.INPUT]}
    outputs = {name: surgery.INTERFACE[name] for name in surgery.OUTPUTS}
    if case == "valid":
        surgery.validate_export(path, inputs, outputs)
    else:
        with pytest.raises(ValueError):
            surgery.validate_export(path, inputs, outputs)


def test_source_must_be_the_hugging_face_file_set(converter: ModuleType) -> None:
    model = load_metadata(MODEL_DIR)
    converter.validate_source(model["conversion"]["default"]["source"])
    with pytest.raises(ValueError, match="Hugging Face file set"):
        converter.validate_source({"type": "file", "uri": "https://example.com/model.pth"})


@pytest.mark.parametrize("case", ["valid", "architecture", "classifier", "features"])
def test_config_must_name_the_architecture_without_a_classifier(
    tmp_path: Path, case: str, converter: ModuleType, convert_helpers: ModuleType
) -> None:
    config = {"architecture": converter.ARCHITECTURE, "num_classes": 0, "num_features": converter.HIDDEN_SIZE}
    if case == "architecture":
        config["architecture"] = "convnext_nano"
    elif case == "classifier":
        config["num_classes"] = 1000
    elif case == "features":
        config["num_features"] = 2 * converter.HIDDEN_SIZE
    (tmp_path / "config.json").write_text(json.dumps(config))
    if case == "valid":
        convert_helpers.validate_config(tmp_path, converter.ARCHITECTURE, converter.HIDDEN_SIZE)
    else:
        with pytest.raises(ValueError, match="config.json declares"):
            convert_helpers.validate_config(tmp_path, converter.ARCHITECTURE, converter.HIDDEN_SIZE)


@pytest.mark.parametrize("case", ["valid", "shape", "nan", "low cosine"])
def test_output_comparison_rejects_shape_nan_and_a_low_cosine(
    case: str, converter: ModuleType, convert_helpers: ModuleType
) -> None:
    expected = np.random.default_rng(0).normal(size=converter.INTERFACE["class_embedding"])
    actual, message = {
        "valid": (2 * expected, None),
        "shape": (expected[:, :1], "Unexpected shape"),
        "nan": (np.full_like(expected, np.nan), "Non-finite"),
        "low cosine": (expected + np.random.default_rng(1).normal(size=expected.shape), "cosine similarity"),
    }[case]
    if message is None:
        assert convert_helpers.compare_outputs(
            "class_embedding", expected, actual, interface=converter.INTERFACE, min_cosine=converter.MIN_COSINE
        ) == pytest.approx(1.0)
    else:
        with pytest.raises(ValueError, match=message):
            convert_helpers.compare_outputs(
                "class_embedding", expected, actual, interface=converter.INTERFACE, min_cosine=converter.MIN_COSINE
            )


def test_converted_graph_has_the_embedding_interface_and_tanh_gelus(converted: Path, surgery: ModuleType) -> None:
    import onnxruntime as ort

    model = onnx.load(converted)
    image = np.random.default_rng(0).normal(size=surgery.INTERFACE[surgery.INPUT]).astype(np.float32)

    def shapes(values: list[onnx.ValueInfoProto]) -> dict[str, list[int]]:
        return {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in values}

    session = ort.InferenceSession(str(converted), providers=["CPUExecutionProvider"])
    class_embedding, patch_embeddings = session.run(list(surgery.OUTPUTS), {surgery.INPUT: image})

    onnx.checker.check_model(model, full_check=True)
    assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", OPSET)]
    assert shapes(model.graph.input) == {surgery.INPUT: surgery.INTERFACE[surgery.INPUT]}
    assert list(shapes(model.graph.output).items()) == [(name, surgery.INTERFACE[name]) for name in surgery.OUTPUTS]
    assert np.isfinite(class_embedding).all() and np.isfinite(patch_embeddings).all()
    # surgery.py writes each GELU in its tanh form, so the published graph has no Erf.
    assert "Erf" not in {node.op_type for node in model.graph.node}
    # Different patches of a varied image get different embeddings.
    assert np.std(patch_embeddings[0], axis=0).mean() > 0
