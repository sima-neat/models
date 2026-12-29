"""Checks of the conversion that cuts SSD-MobileNet V1 at its raw heads."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest

# The official export's opset, which surgery.py keeps.
OPSET = 12
SIZE = 300


def _source_graph(surgery: ModuleType) -> onnx.ModelProto:
    """A stand-in with the source's names: one strided 1x1 Conv per head."""
    helper = onnx.helper
    rng = np.random.default_rng(0)
    # The official graph casts, resizes and scales the image before the network reads it.
    nodes = [
        helper.make_node("Cast", [surgery.SOURCE_INPUTS[0]], ["pixels"], to=onnx.TensorProto.FLOAT),
        helper.make_node("ReduceMean", ["pixels"], ["mean"], axes=[1, 2, 3], keepdims=1),
        helper.make_node("Mul", ["mean", "ramp"], [surgery.NETWORK_INPUT]),
    ]
    ramp = np.linspace(-1, 1, 3 * SIZE * SIZE, dtype=np.float32).reshape(surgery.INPUT_SHAPE)
    initializers = [onnx.numpy_helper.from_array(ramp, "ramp")]

    for name, head in surgery.HEADS.items():
        _, channels, grid, _ = surgery.OUTPUT_SHAPES[name]
        # The smallest power of two times 16 that leaves the grid's cells.
        stride = SIZE if grid == 1 else 16 * 2 ** surgery.GRIDS.index(grid)
        weight = rng.normal(size=(channels, 3, 1, 1)).astype(np.float32)
        initializers.append(onnx.numpy_helper.from_array(weight, f"{name}_w"))
        nodes.append(helper.make_node("Conv", [surgery.NETWORK_INPUT, f"{name}_w"], [head], strides=[stride, stride]))

    inputs = [helper.make_tensor_value_info(surgery.SOURCE_INPUTS[0], onnx.TensorProto.UINT8, [1, None, None, 3])]
    nodes += [helper.make_node("Identity", ["mean"], [name]) for name in surgery.SOURCE_OUTPUTS]
    outputs = [
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 1, 1, 1]) for name in surgery.SOURCE_OUTPUTS
    ]

    graph = helper.make_graph(nodes, "fixture", inputs, outputs, initializers)

    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=8)


def _save(model: onnx.ModelProto, path: Path) -> Path:
    onnx.save(model, path)
    return path


def _shapes(values) -> dict[str, list[int]]:
    return {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in values}


def test_surgery_keeps_the_raw_heads_in_decoder_order(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("onnxruntime")
    surgery = load_script("surgery")
    source = _save(_source_graph(surgery), tmp_path / "source.onnx")

    cut = surgery.prepare_model(source, tmp_path / "out")

    graph = onnx.load(cut).graph
    assert _shapes(graph.input) == {"images": [1, 3, 300, 300]}
    # Neat's decoder takes every box head, then every class head, each from the finest grid to the coarsest.
    outputs = _shapes(graph.output)
    assert list(outputs) == [f"ssd_{role}_{level}" for role in ("loc", "confidence") for level in range(6)]
    assert outputs["ssd_loc_0"] == [1, 12, 19, 19] and outputs["ssd_confidence_5"] == [1, 546, 1, 1]
    assert {node.op_type for node in graph.node} == {"Conv"}
    assert load_script("convert").compare_with_official(source, cut, tmp_path) == 0


def test_a_changed_head_fails_the_comparison(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("onnxruntime")
    converter, surgery = load_script("convert"), load_script("surgery")
    source = _save(_source_graph(surgery), tmp_path / "source.onnx")
    changed = _source_graph(surgery)
    (weight,) = [value for value in changed.graph.initializer if value.name == "ssd_confidence_3_w"]
    weight.CopyFrom(onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(weight) + np.float32(0.01), weight.name))
    cut = surgery.prepare_model(_save(changed, tmp_path / "changed.onnx"), tmp_path / "out")

    with pytest.raises(AssertionError, match="ssd_confidence_3"):
        converter.compare_with_official(source, cut, tmp_path)


def test_surgery_rejects_a_source_without_a_head(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")
    graph = _source_graph(surgery)
    (head,) = [node for node in graph.graph.node if node.output[0] == surgery.HEADS["ssd_loc_2"]]
    head.output[0] = "renamed"

    with pytest.raises(ValueError, match="Unsupported SSD-MobileNet V1 graph"):
        surgery.prepare_model(_save(graph, tmp_path / "source.onnx"), tmp_path / "out")


def test_converted_graph_has_the_interface_neat_decodes(
    converted: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    model = onnx.load(converted)
    onnx.checker.check_model(model, full_check=True)

    assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", OPSET)]
    assert _shapes(model.graph.input) == {surgery.INPUT: surgery.INPUT_SHAPE}
    assert list(_shapes(model.graph.output).items()) == list(surgery.OUTPUT_SHAPES.items())


def test_source_must_be_the_pinned_file(declared_source: dict, load_script: Callable[[str], ModuleType]) -> None:
    converter = load_script("convert")

    converter.validate_source(declared_source)
    with pytest.raises(ValueError, match="ssd_mobilenet_v1_12.onnx"):
        converter.validate_source({"type": "file", "uri": "https://example.com/ssd_mobilenet_v1_10.onnx"})
