"""Small checks for conversion failures that a synthetic smoke input can miss."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from urllib.parse import urlsplit

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model as load_metadata

MODEL_DIR = Path(__file__).resolve().parents[2]
OPSET = onnx_opset_version()


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


@pytest.mark.parametrize("case", ["valid", "shape", "nan", "inf", "different"])
def test_output_agreement(case, converter: ModuleType):
    expected = np.full(converter.OUTPUT_SHAPE, 500.0, dtype=np.float32)
    expected[0, 7, 7] = 900.0
    actual = expected.copy()
    if case == "shape":
        actual = actual[:, :1]
    elif case in {"nan", "inf"}:
        expected[0, 0, 0] = actual[0, 0, 0] = float(case)
    elif case == "different":
        actual[0, 7, 7] = 899.0
    else:
        actual += 0.05
        converter.compare_outputs(expected, actual)
        return
    with pytest.raises((ValueError, AssertionError)):
        converter.compare_outputs(expected, actual)


def _validate_export(converter: ModuleType, path: Path) -> None:
    """The check convert.py runs on the export, with its interface and forbidden shape operations."""
    interface = ({converter.INPUT: converter.INPUT_SHAPE}, {converter.OUTPUT: converter.OUTPUT_SHAPE})
    converter.validate_export(path, *interface, forbidden_ops=converter.SHAPE_OPERATIONS)


@pytest.mark.parametrize("case", ["valid", "opset", "name", "dtype", "shape", "shape_operation"])
def test_fixed_onnx_interface(tmp_path, case, converter: ModuleType):
    helper = onnx.helper
    pixels = helper.make_tensor_value_info("pixel_values", onnx.TensorProto.FLOAT, converter.INPUT_SHAPE)
    depth = helper.make_tensor_value_info("predicted_depth", onnx.TensorProto.FLOAT, converter.OUTPUT_SHAPE)
    if case == "name":
        depth.name = "output"
    elif case == "dtype":
        pixels.type.tensor_type.elem_type = onnx.TensorProto.DOUBLE
    elif case == "shape":
        pixels.type.tensor_type.shape.dim[0].dim_value = 2
    shape = converter.OUTPUT_SHAPE
    zeros = helper.make_tensor(depth.name, onnx.TensorProto.FLOAT, shape, np.zeros(shape).ravel())
    nodes = [helper.make_node("Constant", [], [depth.name], value=zeros)]
    if case == "shape_operation":
        # A padding size left to compute at run time from the input's shape.
        nodes.append(helper.make_node("Shape", ["pixel_values"], ["pixel_shape"]))
    graph = helper.make_graph(nodes, "fixture", [pixels], [depth])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET + 1 if case == "opset" else OPSET)])
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    if case == "valid":
        _validate_export(converter, path)
    else:
        with pytest.raises(ValueError):
            _validate_export(converter, path)


def test_source_is_the_authors_release_checkpoint(converter: ModuleType):
    source = load_metadata(MODEL_DIR)["conversion"]["default"]["source"]
    uri = urlsplit(source["uri"])
    assert (uri.scheme, uri.netloc) == ("https", "github.com")
    assert uri.path.split("/")[1:] == ["isl-org", "MiDaS", "releases", "download", "v2_1", converter.CHECKPOINT]
    converter.validate_source(source)
    with pytest.raises(ValueError, match="checkpoint"):
        converter.validate_source({"type": "file", "uri": "https://example.com/other.pt"})


def test_converted_onnx_keeps_the_interface(converted: Path, converter: ModuleType):
    _validate_export(converter, converted)


def test_converted_onnx_projects_each_refinenet_block_before_its_upsample(
    converted: Path, load_script: Callable[[str], ModuleType]
):
    surgery = load_script("surgery")
    model = onnx.load(converted)
    kernels = {tensor.name: list(tensor.dims[2:]) for tensor in model.graph.initializer}
    producers = {output: node for node in model.graph.node for output in node.output}
    projections = [
        producers[node.input[0]]
        for node in model.graph.node
        if node.op_type == "Resize" and producers[node.input[0]].op_type == "Conv"
    ]

    assert [kernels[conv.input[1]] for conv in projections].count([1, 1]) == surgery.PROJECTIONS
    # Nothing is left for the rewrite to move.
    assert surgery.commute_projections(model) == 0
