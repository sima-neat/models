"""Small checks for conversion failures that a synthetic smoke input can miss."""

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


def _logits(seed=0):
    return np.random.RandomState(seed).normal(0, 4, (1, 150, 128, 128)).astype(np.float32)


@pytest.mark.parametrize("case", ["valid", "shape", "nan", "drift"])
def test_logits_agreement(case, converter: ModuleType, helpers: ModuleType):
    expected = _logits()
    actual = expected + 1e-5
    error, match = ValueError, "Unexpected or non-finite"
    if case == "shape":
        actual = actual[:, :, :-1]
    elif case == "nan":
        actual[0, 0, 0, 0] = np.nan
    elif case == "drift":
        actual = _logits(1)
        error, match = AssertionError, "Not equal to tolerance"
    else:
        helpers.compare_logits(
            expected,
            actual,
            rtol=converter.RTOL,
            atol=converter.ATOL,
            min_class_agreement=converter.MIN_CLASS_AGREEMENT,
        )
        return
    with pytest.raises(error, match=match):
        helpers.compare_logits(
            expected,
            actual,
            rtol=converter.RTOL,
            atol=converter.ATOL,
            min_class_agreement=converter.MIN_CLASS_AGREEMENT,
        )


@pytest.mark.parametrize("case", ["valid", "opset", "order", "dtype", "shape"])
def test_fixed_onnx_interface(tmp_path, case, converter: ModuleType):
    helper = onnx.helper
    values = [
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
        for name, shape in converter.INTERFACE.items()
    ]
    if case == "order":
        values.reverse()
    elif case == "dtype":
        values[0].type.tensor_type.elem_type = onnx.TensorProto.DOUBLE
    elif case == "shape":
        values[1].type.tensor_type.shape.dim[1].dim_value = 19
    shape = [dim.dim_value for dim in values[1].type.tensor_type.shape.dim]
    node = helper.make_node(
        "Constant",
        [],
        [values[1].name],
        value=helper.make_tensor(values[1].name, onnx.TensorProto.FLOAT, shape, np.zeros(int(np.prod(shape)))),
    )
    graph = helper.make_graph([node], "fixture", values[:1], values[1:])
    opset = OPSET + 1 if case == "opset" else OPSET
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    inputs = {"pixel_values": converter.INTERFACE["pixel_values"]}
    outputs = {"logits": converter.INTERFACE["logits"]}
    if case == "valid":
        validate_export(path, inputs, outputs)
    else:
        with pytest.raises(ValueError):
            validate_export(path, inputs, outputs)


def test_source_must_be_the_pinned_checkpoint(converter: ModuleType):
    model = load_metadata(ROOT / "models/segformer_b0_ade_512")
    converter.validate_source(model["conversion"]["default"]["source"])
    source = dict(model["conversion"]["default"]["source"])
    source["files"] = [item for item in source["files"] if item["path"] != "model.safetensors"]
    with pytest.raises(ValueError, match="config.json, model.safetensors"):
        converter.validate_source(source)


def test_bf16_regions_match_the_converted_graph(converted: Path, load_script: Callable[[str], ModuleType]):
    # The mixed build's region walks must find exactly their declared operations in the exported graph.
    quantize = load_script("quantize")
    marks = quantize.precision_marks(onnx.load(converted), list(quantize.BF16_REGIONS))

    assert sum(mark == "bfloat16" for mark in marks.values()) == sum(quantize.BF16_REGIONS.values())
