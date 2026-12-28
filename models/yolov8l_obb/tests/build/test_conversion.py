"""Small checks for conversion failures that a synthetic smoke input can miss."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model as load_metadata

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
    levels = [128, 64, 32]
    boxes = [np.random.RandomState(level).normal(0, 4, (1, 64, level, level)).astype(np.float32) for level in levels]
    scores = [
        np.random.RandomState(level + 1).normal(0, 4, (1, 15, level, level)).astype(np.float32) for level in levels
    ]
    angles = [
        np.random.RandomState(level + 2).normal(0, 2, (1, 1, level, level)).astype(np.float32) for level in levels
    ]
    joined_angles = np.concatenate([value.reshape(1, 1, -1) for value in angles], axis=2)
    expected = {
        "boxes": Reference(np.concatenate([value.reshape(1, 64, -1) for value in boxes], axis=2)),
        "scores": Reference(np.concatenate([value.reshape(1, 15, -1) for value in scores], axis=2)),
        "angle": Reference((1 / (1 + np.exp(-joined_angles)) - 0.25) * np.pi),
    }
    return expected, [*boxes, *scores, *angles]


@pytest.mark.parametrize("case", ["valid", "level_order", "angle", "shape", "nan"])
def test_head_agreement(case, converter: ModuleType, convert_helpers: ModuleType):
    expected, actual = _heads()
    error, match = ValueError, "Unexpected or non-finite"
    if case == "level_order":
        actual[3], actual[4] = actual[4], actual[3]
        error, match = AssertionError, "scores"
    elif case == "angle":
        # A raw logit compared without the radian mapping must fail.
        expected["angle"] = Reference(np.concatenate([value.reshape(1, 1, -1) for value in actual[6:]], axis=2))
        error, match = AssertionError, "angle"
    elif case == "shape":
        actual[0] = actual[0][:, :, :-1]
    elif case == "nan":
        actual[8] = actual[8].copy()
        actual[8][0, 0, 0, 0] = np.nan
    else:
        actual = [value + 1e-5 for value in actual]
        convert_helpers.compare_heads(expected, actual, rtol=converter.RTOL, atol=converter.ATOL)
        return
    with pytest.raises(error, match=match):
        convert_helpers.compare_heads(expected, actual, rtol=converter.RTOL, atol=converter.ATOL)


@pytest.mark.parametrize("case", ["valid", "opset", "order", "dtype", "shape"])
def test_fixed_onnx_interface(tmp_path, case, converter: ModuleType, load_script: Callable[[str], ModuleType]):
    surgery = load_script("surgery")
    inputs = {surgery.INPUT: surgery.INPUT_SHAPE}
    outputs = surgery.SOURCE_OUTPUT_SHAPES
    helper = onnx.helper
    values = [
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
        for name, shape in {**inputs, **outputs}.items()
    ]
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
        value=helper.make_tensor(values[1].name, onnx.TensorProto.FLOAT, [1, 20, 21504], np.zeros(20 * 21504)),
    )
    graph = helper.make_graph([node], "fixture", values[:1], values[1:])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET + 1 if case == "opset" else OPSET)])
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    if case == "valid":
        converter.validate_export(path, inputs, outputs)
    else:
        with pytest.raises(ValueError):
            converter.validate_export(path, inputs, outputs)


def test_converted_graph_is_cut_at_the_nine_raw_heads(converted: Path, load_script: Callable[[str], ModuleType]):
    surgery = load_script("surgery")
    model = onnx.load(converted)
    onnx.checker.check_model(model, full_check=True)

    def shapes(values):
        return {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in values}

    assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", OPSET)]
    assert shapes(model.graph.input) == {surgery.INPUT: surgery.INPUT_SHAPE}
    assert list(shapes(model.graph.output).items()) == list(surgery.OUTPUT_SHAPES.items())


def test_source_must_be_the_pinned_checkpoint(converter: ModuleType):
    model = load_metadata(ROOT / "models/yolov8l_obb")
    converter.validate_source(model["conversion"]["default"]["source"])
    for other in ("yolov8l.pt", "yolo11l-obb.pt"):
        with pytest.raises(ValueError, match="yolov8l-obb.pt"):
            converter.validate_source({"type": "file", "uri": f"hf://models/example/checkpoints@main/{other}"})
