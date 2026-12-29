"""Checks of the conversion that cuts the official YuNet-n ONNX at its 12 raw head maps."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper

# The official export's opset, which surgery.py keeps.
OFFICIAL_OPSET = 11


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


def _yunet_like(path: Path, surgery: ModuleType, *, broken: str | None = None, scale: float = 1e-4) -> Path:
    """A graph with YuNet's input and head tails: each head is Conv, Transpose(0, 2, 3, 1) and Reshape, then a Sigmoid
    on the scores. The broken head transposes channels first."""
    rng = np.random.default_rng(0)
    nodes, initializers, outputs = [], [], []
    for name in surgery.OUTPUTS:
        head, stride = name.split("_")
        channels, stride = surgery.HEADS[head], int(stride)
        weight = rng.normal(0, scale, (channels, 3, stride, stride)).astype(np.float32)
        initializers += [
            numpy_helper.from_array(weight, f"{name}_w"),
            numpy_helper.from_array(np.array([1, -1, channels], np.int64), f"{name}_shape"),
        ]
        scored = head in ("cls", "obj")
        perm = [0, 3, 2, 1] if name == broken else [0, 2, 3, 1]
        nodes += [
            helper.make_node(
                "Conv",
                ["input", f"{name}_w"],
                [f"{name}_conv"],
                strides=[stride, stride],
                kernel_shape=[stride, stride],
            ),
            helper.make_node("Transpose", [f"{name}_conv"], [f"{name}_t"], perm=perm),
            helper.make_node("Reshape", [f"{name}_t", f"{name}_shape"], [f"{name}_r" if scored else name]),
        ]
        if scored:
            nodes.append(helper.make_node("Sigmoid", [f"{name}_r"], [name]))
        outputs.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, surgery.SOURCE_OUTPUT_SHAPES[name]))
    graph = helper.make_graph(
        nodes,
        "yunet_like",
        [helper.make_tensor_value_info(surgery.INPUT, onnx.TensorProto.FLOAT, surgery.INPUT_SHAPE)],
        outputs,
        initializers,
    )
    opset = [helper.make_opsetid("", OFFICIAL_OPSET)]
    onnx.save(helper.make_model(graph, opset_imports=opset, ir_version=6), path)
    return path


def test_surgery_exposes_the_head_maps_and_keeps_upstream_outputs_exactly(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    from onnx.reference import ReferenceEvaluator

    surgery = load_script("surgery")
    source = _yunet_like(tmp_path / "yunet.onnx", surgery)

    cut = surgery.prepare_model(source, tmp_path / "graphs")

    graph = onnx.load(cut).graph
    assert {node.op_type for node in graph.node} == {"Conv", "Sigmoid"}
    assert {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in graph.output} == (
        surgery.OUTPUT_SHAPES
    )
    image = np.random.default_rng(1).uniform(0, 255, surgery.INPUT_SHAPE).astype(np.float32)
    expected = ReferenceEvaluator(str(source)).run(surgery.OUTPUTS, {surgery.INPUT: image})
    actual = ReferenceEvaluator(str(cut)).run(surgery.OUTPUTS, {surgery.INPUT: image})
    for name, upstream, head in zip(surgery.OUTPUTS, expected, actual, strict=True):
        channels = surgery.HEADS[name.split("_")[0]]
        np.testing.assert_array_equal(head.transpose(0, 2, 3, 1).reshape(1, -1, channels), upstream, err_msg=name)


def test_surgery_rejects_a_head_that_does_not_flatten_channels_last(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    source = _yunet_like(tmp_path / "yunet.onnx", surgery, broken="kps_32")

    with pytest.raises(ValueError, match="kps_32's Transpose permutes"):
        surgery.prepare_model(source, tmp_path / "graphs")


@pytest.mark.parametrize("case", ["valid", "mismatch"])
def test_comparison_with_the_official_graph(
    tmp_path: Path, load_script: Callable[[str], ModuleType], converter: ModuleType, case: str
) -> None:
    surgery = load_script("surgery")
    official = _yunet_like(tmp_path / "official.onnx", surgery)
    # A cut of different weights stands in for a cut that changed what a head returns.
    cut_from = official if case == "valid" else _yunet_like(tmp_path / "other.onnx", surgery, scale=2e-4)
    cut = surgery.prepare_model(cut_from, tmp_path / "graphs")

    if case == "valid":
        assert converter.compare_with_official(official, cut) <= converter.TOLERANCE
    else:
        with pytest.raises(AssertionError, match="Not equal to tolerance"):
            converter.compare_with_official(official, cut)


def test_source_must_be_the_official_onnx(converter: ModuleType, declared_source: dict) -> None:
    converter.validate_source(declared_source)
    with pytest.raises(ValueError, match=converter.OFFICIAL_GRAPH):
        converter.validate_source({"type": "file", "uri": "https://example.com/yunet_s_640_640.onnx"})


def test_converted_graph_keeps_the_official_opset_and_returns_the_head_maps(
    converted: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    model = onnx.load(converted)
    onnx.checker.check_model(model, full_check=True)

    def shapes(values):
        return {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in values}

    assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", OFFICIAL_OPSET)]
    assert shapes(model.graph.input) == {surgery.INPUT: surgery.INPUT_SHAPE}
    assert [value.name for value in model.graph.output] == surgery.OUTPUTS
    assert shapes(model.graph.output) == surgery.OUTPUT_SHAPES
    assert {node.op_type for node in model.graph.node} <= {"Conv", "Relu", "MaxPool", "Resize", "Add", "Sigmoid"}
