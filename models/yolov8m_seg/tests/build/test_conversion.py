"""Small checks for conversion failures that a synthetic smoke input can miss, and of the cut on the converted ONNX."""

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


def _upstream_outputs() -> list[np.ndarray]:
    rng = np.random.default_rng(352)
    return [rng.normal(0, 1, (1, 116, 8400)).astype(np.float32), rng.normal(0, 1, (1, 32, 160, 160)).astype(np.float32)]


@pytest.mark.parametrize("case", ["valid", "shape", "nan", "changed", "proto_shape", "proto_nan", "proto_changed"])
def test_complete_upstream_output_agreement(case, converter: ModuleType):
    expected = _upstream_outputs()
    predictions, proto = (value.copy() for value in expected)
    error, match = ValueError, "non-finite"
    if case == "shape":
        predictions, match = predictions[:, :, :-1], "predictions"
    elif case == "nan":
        predictions[0, 0, 0] = np.nan
    elif case == "changed":
        predictions[0, 0, 0] += 1
        error, match = AssertionError, "predictions"
    elif case == "proto_shape":
        proto, match = proto[:, :-1], "prototypes"
    elif case == "proto_nan":
        proto[0, 3, 5, 5] = np.nan
    elif case == "proto_changed":
        proto[0, 3] += 0.1
        error, match = AssertionError, "prototypes"
    else:
        converter.compare_outputs(expected, [predictions + 1e-5, proto + 1e-5])
        return

    with pytest.raises(error, match=match):
        converter.compare_outputs(expected, [predictions, proto])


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
        values[1].type.tensor_type.shape.dim[1].dim_value = 100
    nodes = [
        helper.make_node(
            "Constant",
            [],
            [value.name],
            value=helper.make_tensor(value.name, onnx.TensorProto.FLOAT, shape, np.zeros(int(np.prod(shape)))),
        )
        for value, shape in zip(values[1:], [[1, 116, 8400], [1, 32, 160, 160]])
    ]
    graph = helper.make_graph(nodes, "fixture", values[:1], values[1:])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET + 1 if case == "opset" else OPSET)])
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    if case == "valid":
        converter.validate_export(path)
    else:
        with pytest.raises(ValueError):
            converter.validate_export(path)


def test_source_must_be_the_pinned_checkpoint(converter: ModuleType):
    model = load_metadata(ROOT / "models/yolov8m_seg")
    converter.validate_source(model["conversion"]["default"]["source"])
    with pytest.raises(ValueError, match="yolov8m-seg.pt"):
        converter.validate_source({"type": "file", "uri": "hf://models/Ultralytics/YOLOv8@main/yolov8m.pt"})


def test_converted_onnx_keeps_the_upstream_interface(converted: Path, converter: ModuleType):
    converter.validate_export(converted)


def _upstream_decode(accuracy: ModuleType, outputs: list[np.ndarray]) -> np.ndarray:
    """Turn the cut heads, NHWC as the MPK returns them, back into Ultralytics' output0: per anchor the box centre
    and size in pixels, the 80 class scores, then the 32 mask coefficients."""
    distributions = np.concatenate([output.reshape(-1, 64) for output in outputs[:3]])
    logits = np.concatenate([output.reshape(-1, 80) for output in outputs[3:6]])
    coefficients = np.concatenate([output.reshape(-1, 32) for output in outputs[6:9]])
    distances = accuracy.edge_distances(distributions)
    corners = np.hstack([accuracy.ANCHORS - distances[:, :2], accuracy.ANCHORS + distances[:, 2:]])
    corners *= accuracy.ANCHOR_STRIDES
    centres, sizes = (corners[:, :2] + corners[:, 2:]) / 2, corners[:, 2:] - corners[:, :2]
    return np.hstack([centres, sizes, accuracy.sigmoid(logits), coefficients]).T[None]


@pytest.mark.parametrize("seed", [123, 124])
def test_cut_heads_reproduce_the_upstream_outputs(
    tmp_path: Path, converted: Path, seed: int, load_script: Callable[[str], ModuleType]
):
    ort = pytest.importorskip("onnxruntime")
    surgery, accuracy = load_script("surgery"), load_script("accuracy")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    sample = np.random.RandomState(seed).uniform(0, 1, surgery.INPUT_SHAPE).astype(np.float32)
    source = ort.InferenceSession(str(converted), sess_options=options, providers=["CPUExecutionProvider"])
    predictions, proto = source.run(["output0", "output1"], {"images": sample})

    cut = ort.InferenceSession(
        str(surgery.prepare_model(converted, tmp_path)), sess_options=options, providers=["CPUExecutionProvider"]
    )
    heads = cut.run(surgery.OUTPUTS, {"images": sample})

    outputs = [head.transpose(0, 2, 3, 1) for head in heads]
    assert [output.shape for output in outputs] == accuracy.OUTPUT_SHAPES
    np.testing.assert_allclose(_upstream_decode(accuracy, outputs), predictions, rtol=1e-5, atol=1e-3)
    np.testing.assert_array_equal(heads[-1], proto)
