"""Small checks for conversion failures that a synthetic smoke input can miss."""

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model as load_metadata
from model_utils.onnx_graph import validate_export

OPSET = onnx_opset_version()
ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


@pytest.fixture
def helpers(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("utils.convert_helpers")


@pytest.mark.parametrize("case", ["valid", "permuted", "shape", "nan", "inf"])
def test_output_agreement(case, converter: ModuleType, helpers: ModuleType):
    tolerance = {"rtol": converter.RTOL, "atol": converter.ATOL}
    expected = [np.zeros(helpers.INTERFACE[name], dtype=np.float32) for name in helpers.SOURCE_OUTPUTS]
    expected[0][0, 0, 0] = 0.5
    actual = [x.copy() for x in expected]
    if case == "permuted":
        actual[0] = actual[0][:, ::-1]
    elif case == "shape":
        actual[0] = actual[0][:, :1]
    elif case in {"nan", "inf"}:
        expected[0][0, 0, 0] = actual[0][0, 0, 0] = float(case)
    else:
        actual[0] += 1e-5
        helpers.compare_outputs(expected, actual, **tolerance)
        return
    with pytest.raises((ValueError, AssertionError)):
        helpers.compare_outputs(expected, actual, **tolerance)


@pytest.mark.parametrize("case", ["valid", "opset", "order", "dtype", "shape"])
def test_fixed_onnx_interface(tmp_path, case, helpers: ModuleType, load_script: Callable[[str], ModuleType]):
    surgery = load_script("surgery")
    helper = onnx.helper
    values = [
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in helpers.INTERFACE.items()
    ]
    if case == "order":
        values[1:] = values[:0:-1]
    elif case == "dtype":
        values[0].type.tensor_type.elem_type = onnx.TensorProto.DOUBLE
    elif case == "shape":
        values[0].type.tensor_type.shape.dim[0].dim_value = 2
    nodes = [
        helper.make_node(
            "Constant",
            [],
            [value.name],
            value=helper.make_tensor(
                value.name,
                onnx.TensorProto.FLOAT,
                helpers.INTERFACE[value.name],
                np.zeros(helpers.INTERFACE[value.name]).ravel(),
            ),
        )
        for value in values[1:]
    ]
    graph = helper.make_graph(nodes, "fixture", values[:1], values[1:])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", OPSET + 1 if case == "opset" else OPSET)], ir_version=10
    )
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    if case == "valid":
        validate_export(path, {surgery.INPUT: surgery.INPUT_SHAPE}, surgery.SOURCE_OUTPUT_SHAPES)
    else:
        with pytest.raises(ValueError):
            validate_export(path, {surgery.INPUT: surgery.INPUT_SHAPE}, surgery.SOURCE_OUTPUT_SHAPES)


def test_converted_graph_is_rewritten_and_ends_at_the_box_logits(
    converted: Path, load_script: Callable[[str], ModuleType]
):
    surgery = load_script("surgery")
    model = onnx.load(converted)
    onnx.checker.check_model(model, full_check=True)

    def shapes(values):
        return {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in values}

    assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", OPSET)]
    assert shapes(model.graph.input) == {surgery.INPUT: surgery.INPUT_SHAPE}
    assert list(shapes(model.graph.output).items()) == list(surgery.OUTPUT_SHAPES.items())
    assert "Sigmoid" not in {node.op_type for node in model.graph.node}


def test_source_must_be_the_hugging_face_file_set(converter: ModuleType):
    model = load_metadata(ROOT / "models/detr_resnet_101")
    converter.validate_source(model["conversion"]["default"]["source"])
    pth = {"type": "file", "uri": "https://example.com/checkpoint.pth"}
    with pytest.raises(ValueError, match="Hugging Face file set"):
        converter.validate_source(pth)


@pytest.mark.parametrize("field", ["valid", "model_type", "backbone", "dilation", "num_queries"])
def test_config_must_name_this_edition(tmp_path, field, converter: ModuleType, helpers: ModuleType):
    config = {"model_type": "detr", "backbone": converter.BACKBONE, "dilation": converter.DILATION, "num_queries": 100}
    other_edition = {
        "model_type": "rf_detr",
        "backbone": "resnet50" if converter.BACKBONE == "resnet101" else "resnet101",
        "dilation": not converter.DILATION,
        "num_queries": 300,
    }
    if field != "valid":
        config[field] = other_edition[field]
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if field == "valid":
        helpers.validate_config(tmp_path, backbone=converter.BACKBONE, dilation=converter.DILATION)
    else:
        with pytest.raises(ValueError, match="config.json declares"):
            helpers.validate_config(tmp_path, backbone=converter.BACKBONE, dilation=converter.DILATION)


def test_converted_graph_keeps_no_trigonometry_or_mask(converted: Path):
    """The sine position embedding and the all-ones pixel mask fold to constants at the fixed input size."""
    model = onnx.load(converted)
    operations = {node.op_type for node in model.graph.node}
    assert not operations & {"Sin", "Cos", "CumSum", "Constant", "Shape", "ConstantOfShape"}
