"""Verify the upstream output contract and conversion's numerical guard."""

from urllib.parse import urlsplit

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model
from model_utils.onnx_graph import validate_export

OPSET = onnx_opset_version()


@pytest.mark.parametrize("case", ["valid", "shape", "nan", "changed"])
def test_raw_heads_agree_with_the_official_model(case, load_script):
    converter = load_script("convert")
    helpers = load_script("utils.convert_helpers")
    surgery = load_script("surgery")
    tolerance = {"rtol": converter.RTOL, "atol": converter.ATOL}
    rng = np.random.default_rng(443)
    expected = {
        name: rng.normal(size=(1, shape[1], 4, 4)).astype(np.float32) for name, shape in surgery.OUTPUT_SHAPES.items()
    }
    actual = [expected[name].copy() for name in surgery.OUTPUTS]
    if case == "shape":
        actual[0] = actual[0][..., :-1]
        with pytest.raises(ValueError):
            helpers.compare_heads(expected, actual, **tolerance)
    elif case == "nan":
        actual[-1][0, 0, 0, 0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            helpers.compare_heads(expected, actual, **tolerance)
    elif case == "changed":
        actual[4][0, 0, 0, 0] += 1
        with pytest.raises(AssertionError):
            helpers.compare_heads(expected, actual, **tolerance)
    else:
        helpers.compare_heads(expected, actual, **tolerance)


def test_source_is_the_original_megvii_checkpoint(model_dir, load_script):
    converter = load_script("convert")
    model = load_model(model_dir)
    source = model["conversion"]["default"]["source"]
    uri = urlsplit(source["uri"])
    assert (uri.scheme, uri.netloc) == ("https", "github.com")
    assert uri.path.split("/")[1:] == [
        "Megvii-BaseDetection",
        "YOLOX",
        "releases",
        "download",
        "0.1.1rc0",
        converter.CHECKPOINT,
    ]
    converter.validate_source(source)
    with pytest.raises(ValueError, match="checkpoint"):
        converter.validate_source({"type": "file", "uri": "https://example.com/other.pth"})


@pytest.mark.parametrize("case", ["valid", "opset", "shape", "dtype"])
def test_converted_interface_is_fixed(tmp_path, case, load_script):
    surgery = load_script("surgery")
    interface = {surgery.INPUT: surgery.INPUT_SHAPE, **surgery.SOURCE_OUTPUT_SHAPES}
    helper = onnx.helper
    values = [helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, s) for n, s in interface.items()]
    if case == "shape":
        values[1].type.tensor_type.shape.dim[2].dim_value = 84
    if case == "dtype":
        values[0].type.tensor_type.elem_type = onnx.TensorProto.DOUBLE
    graph = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["predictions"],
                value=onnx.numpy_helper.from_array(np.zeros(interface["predictions"], np.float32)),
            )
        ],
        "fixture",
        values[:1],
        values[1:],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET + 1 if case == "opset" else OPSET)])
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    if case == "valid":
        validate_export(path, {surgery.INPUT: surgery.INPUT_SHAPE}, surgery.SOURCE_OUTPUT_SHAPES)
    else:
        with pytest.raises(ValueError):
            validate_export(path, {surgery.INPUT: surgery.INPUT_SHAPE}, surgery.SOURCE_OUTPUT_SHAPES)


def test_converted_graph_is_cut_at_the_nine_raw_heads(converted, load_script):
    surgery = load_script("surgery")
    model = onnx.load(converted)
    onnx.checker.check_model(model, full_check=True)

    def shapes(values):
        return {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in values}

    assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", OPSET)]
    assert shapes(model.graph.input) == {surgery.INPUT: surgery.INPUT_SHAPE}
    assert list(shapes(model.graph.output).items()) == list(surgery.OUTPUT_SHAPES.items())
