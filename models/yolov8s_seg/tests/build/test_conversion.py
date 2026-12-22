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
def convert_helpers(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("utils.convert_helpers")


class Reference:
    """Stands in for the torch tensors Ultralytics returns: compare_heads only calls numpy()."""

    def __init__(self, array):
        self.array = array

    def numpy(self):
        return self.array


def _heads():
    levels = [80, 40, 20]
    actual, expected = [], {}
    for key, channels, scale in (("boxes", 64, 4), ("scores", 80, 4), ("mask_coefficient", 32, 2)):
        values = [
            np.random.RandomState(level + channels).normal(0, scale, (1, channels, level, level)).astype(np.float32)
            for level in levels
        ]
        expected[key] = Reference(np.concatenate([value.reshape(1, channels, -1) for value in values], axis=2))
        actual.extend(values)
    proto = np.random.RandomState(7).normal(0, 1, (1, 32, 160, 160)).astype(np.float32)
    expected["proto"] = Reference(proto)
    return expected, actual, proto.copy()


@pytest.mark.parametrize("case", ["valid", "level_order", "shape", "nan", "coefficient", "proto", "proto_nan"])
def test_head_agreement(case, converter: ModuleType, convert_helpers: ModuleType):
    expected, actual, proto = _heads()
    error, match = ValueError, "Unexpected or non-finite"
    if case == "level_order":
        actual[3], actual[4] = actual[4], actual[3]
        error, match = AssertionError, "scores"
    elif case == "shape":
        actual[0] = actual[0][:, :, :-1]
    elif case == "nan":
        actual[5] = actual[5].copy()
        actual[5][0, 0, 0, 0] = np.nan
    elif case == "coefficient":
        actual[7] = actual[7] + 0.1
        error, match = AssertionError, "mask_coefficient"
    elif case == "proto":
        proto[0, 3] += 0.1
        error, match = AssertionError, "proto"
    elif case == "proto_nan":
        proto[0, 3, 5, 5] = np.nan
    else:
        actual = [value + 1e-5 for value in actual]
        convert_helpers.compare_heads(expected, actual, proto + 1e-5, rtol=converter.RTOL, atol=converter.ATOL)
        return
    with pytest.raises(error, match=match):
        convert_helpers.compare_heads(expected, actual, proto, rtol=converter.RTOL, atol=converter.ATOL)


@pytest.mark.parametrize("case", ["valid", "opset", "order", "dtype", "shape"])
def test_fixed_onnx_interface(tmp_path, case, load_script: Callable[[str], ModuleType]):
    surgery = load_script("surgery")
    helper = onnx.helper
    interface = {surgery.INPUT: surgery.INPUT_SHAPE, **surgery.SOURCE_OUTPUT_SHAPES}
    values = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in interface.items()]
    if case == "order":
        values.reverse()
    elif case == "dtype":
        values[0].type.tensor_type.elem_type = onnx.TensorProto.DOUBLE
    elif case == "shape":
        values[1].type.tensor_type.shape.dim[1].dim_value = 100
    node = helper.make_node(
        "Constant",
        [],
        [values[1].name],
        value=helper.make_tensor(values[1].name, onnx.TensorProto.FLOAT, [1, 116, 8400], np.zeros(116 * 8400)),
    )
    proto = helper.make_node(
        "Constant",
        [],
        [values[2].name],
        value=helper.make_tensor(values[2].name, onnx.TensorProto.FLOAT, [1, 32, 160, 160], np.zeros(32 * 160 * 160)),
    )
    graph = helper.make_graph([node, proto], "fixture", values[:1], values[1:])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET + 1 if case == "opset" else OPSET)])
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    if case == "valid":
        validate_export(path, {surgery.INPUT: surgery.INPUT_SHAPE}, surgery.SOURCE_OUTPUT_SHAPES)
    else:
        with pytest.raises(ValueError):
            validate_export(path, {surgery.INPUT: surgery.INPUT_SHAPE}, surgery.SOURCE_OUTPUT_SHAPES)


def test_converted_graph_is_cut_at_the_nine_raw_heads_and_prototypes(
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


def test_source_must_be_the_pinned_checkpoint(converter: ModuleType):
    model = load_metadata(ROOT / "models/yolov8s_seg")
    converter.validate_source(model["conversion"]["default"]["source"])
    with pytest.raises(ValueError, match="yolov8s-seg.pt"):
        converter.validate_source({"type": "file", "uri": "hf://models/Ultralytics/YOLOv8@main/yolov8s.pt"})
