"""Checks of the conversion that cuts SSD-MobileNet V3 at its raw heads."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import open_session

OPSET = onnx_opset_version()
SIZE = 320


def _source_graph(surgery: ModuleType) -> onnx.ModelProto:
    """A stand-in with the source's names: one strided 1x1 Conv per head."""
    helper = onnx.helper
    rng = np.random.default_rng(0)
    # TorchVision normalizes the image before its first convolution reads it.
    nodes = [
        helper.make_node("Mul", [surgery.SOURCE_INPUTS[0], "two"], ["doubled"]),
        helper.make_node("Sub", ["doubled", "one"], ["normalized"]),
        helper.make_node("Conv", ["normalized", "first"], ["features"], name=surgery.FIRST_CONV),
    ]
    initializers = [
        onnx.numpy_helper.from_array(np.float32(2), "two"),
        onnx.numpy_helper.from_array(np.float32(1), "one"),
        onnx.numpy_helper.from_array(np.eye(3, dtype=np.float32)[..., None, None], "first"),
    ]

    for name, head in surgery.HEADS.items():
        _, channels, grid, _ = surgery.OUTPUT_SHAPES[name]
        # The smallest power of two times 16 that leaves the grid's cells.
        stride = SIZE if grid == 1 else 16 * 2 ** surgery.GRIDS.index(grid)
        weight = rng.normal(size=(channels, 3, 1, 1)).astype(np.float32)
        initializers.append(onnx.numpy_helper.from_array(weight, f"{name}_w"))
        nodes.append(helper.make_node("Conv", ["features", f"{name}_w"], [head], strides=[stride, stride]))

    nodes += [helper.make_node("ReduceMean", ["features"], [name]) for name in surgery.SOURCE_OUTPUTS]
    inputs = [helper.make_tensor_value_info(surgery.SOURCE_INPUTS[0], onnx.TensorProto.FLOAT, surgery.INPUT_SHAPE)]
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
    assert _shapes(graph.input) == {"images": [1, 3, 320, 320]}
    # Neat's decoder takes every box head, then every class head, each from the finest grid to the coarsest.
    outputs = _shapes(graph.output)
    assert list(outputs) == [f"ssd_{role}_{level}" for role in ("loc", "confidence") for level in range(6)]
    assert outputs["ssd_loc_0"] == [1, 24, 20, 20] and outputs["ssd_confidence_5"] == [1, 546, 1, 1]
    assert {node.op_type for node in graph.node} == {"Conv"}
    pixels = np.random.default_rng(1).uniform(-1, 1, surgery.INPUT_SHAPE).astype(np.float32)
    reference = onnx.load(source)
    reference.graph.output.extend(onnx.helper.make_empty_tensor_value_info(name) for name in surgery.HEADS.values())
    onnx.save(reference, tmp_path / "reference.onnx")
    expected = open_session(tmp_path / "reference.onnx").run(
        list(surgery.HEADS.values()), {surgery.SOURCE_INPUTS[0]: (pixels + 1) / 2}
    )
    actual = open_session(cut).run(surgery.OUTPUTS, {surgery.INPUT: pixels})
    for expected_head, head in zip(expected, actual, strict=True):
        np.testing.assert_allclose(head, expected_head, atol=1e-5)


def test_surgery_rejects_a_source_without_a_head(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")
    graph = _source_graph(surgery)
    (head,) = [node for node in graph.graph.node if node.output[0] == surgery.HEADS["ssd_loc_2"]]
    head.output[0] = "renamed"

    with pytest.raises(ValueError, match="Unsupported SSD-MobileNet V3 graph"):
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
    with pytest.raises(ValueError, match="ssdlite320_mobilenet_v3_large_coco"):
        converter.validate_source({"type": "file", "uri": "https://example.com/ssd300_vgg16_coco-b556d3b4.pth"})
