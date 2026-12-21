"""Small checks for conversion failures that a synthetic smoke input can miss."""

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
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
    expected = [np.zeros(helpers.INTERFACE[name], dtype=np.float32) for name in helpers.OUTPUTS]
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
        helpers.compare_outputs(expected, actual, converter.EXPORT_TOLERANCE, converter.RMS_SCALED_OUTPUTS)
        return
    with pytest.raises((ValueError, AssertionError)):
        helpers.compare_outputs(expected, actual, converter.EXPORT_TOLERANCE, converter.RMS_SCALED_OUTPUTS)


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
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET + 1 if case == "opset" else OPSET)])
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    if case == "valid":
        validate_export(path, {surgery.INPUT: surgery.INPUT_SHAPE}, surgery.OUTPUT_SHAPES)
    else:
        with pytest.raises(ValueError):
            validate_export(path, {surgery.INPUT: surgery.INPUT_SHAPE}, surgery.OUTPUT_SHAPES)


def _shapes(values) -> list[tuple[str, list[int]]]:
    return [(value.name, [d.dim_value for d in value.type.tensor_type.shape.dim]) for value in values]


def test_converted_graphs_are_the_backbone_and_decoder(converted: Path, load_script: Callable[[str], ModuleType]):
    surgery = load_script("surgery")
    backbone_name, decoder_name = conversion_outputs(ROOT / "models/rf_detr_seg_nano")
    assert converted.name == backbone_name
    backbone, decoder = onnx.load(converted), onnx.load(converted.with_name(decoder_name))
    for graph in (backbone, decoder):
        onnx.checker.check_model(graph)
        assert {opset.domain: opset.version for opset in graph.opset_import} == {"": OPSET}

    boundary = surgery.BOUNDARY_SHAPES
    assert _shapes(backbone.graph.input) == [(surgery.INPUT, surgery.INPUT_SHAPE)]
    assert _shapes(backbone.graph.output) == [
        (name, boundary[name]) for name in (surgery.FEATURES, surgery.SCORES, surgery.BOXES)
    ]
    assert _shapes(decoder.graph.input) == [(name, boundary[name]) for name in (surgery.FEATURES, surgery.PROPOSALS)]
    assert _shapes(decoder.graph.output) == list(surgery.OUTPUT_SHAPES.items())

    # Project each mask block's 4-D features directly, without flattening them for Gemm.
    mask_features = {
        node.output[0]
        for node in decoder.graph.node
        if node.op_type == "LayerNormalization" and node.name.startswith("/model/blocks.")
    }
    projected = {node.input[0] for node in decoder.graph.node if node.op_type == "MatMul"}
    assert mask_features and mask_features <= projected


def test_source_must_be_the_hugging_face_file_set(converter: ModuleType):
    model = load_metadata(ROOT / "models/rf_detr_seg_nano")
    converter.validate_source(model["conversion"]["default"]["source"])
    pth = {"type": "file", "uri": "https://example.com/checkpoint.pth"}
    with pytest.raises(ValueError, match="Hugging Face file set"):
        converter.validate_source(pth)


@pytest.mark.parametrize("model_type", ["rf_detr", "detr"])
def test_config_must_name_rf_detr(tmp_path, model_type, helpers: ModuleType):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
    if model_type == "rf_detr":
        helpers.validate_config(tmp_path)
    else:
        with pytest.raises(ValueError, match="rf_detr"):
            helpers.validate_config(tmp_path)


def _split_fixture(helpers: ModuleType, surgery: ModuleType, folder: Path, case: str) -> list[Path]:
    """Write a small export and its two halves, with the same interfaces and a fixed score and box per proposal."""
    helper, array = onnx.helper, onnx.numpy_helper.from_array
    boundary, queries = surgery.BOUNDARY_SHAPES, surgery.QUERY_COUNT
    rng = np.random.default_rng(0)
    scores = np.linspace(1, 0, surgery.PROPOSAL_COUNT, dtype=np.float32)
    rng.shuffle(scores)
    best, second = np.argsort(-scores)[:2]
    split_scores = scores.copy()
    if case == "tie":
        split_scores[[best, second]] = scores[best]
        split_scores[second] += 1e-6
    elif case == "different proposals":
        split_scores[best] = -1

    boxes = rng.random(boundary[surgery.BOXES], dtype=np.float32)
    weights = {
        name: rng.random((4, int(np.prod(shape[2:]))), dtype=np.float32)
        for name, shape in helpers.OUTPUT_SHAPES.items()
    }

    def value(name: str, shape: list[int]):
        return helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)

    def head(scale: float) -> tuple[list, list]:
        """Every output is a projection of the selected boxes."""
        nodes, constants = [], []
        for name, shape in helpers.OUTPUT_SHAPES.items():
            nodes += [
                helper.make_node("MatMul", [surgery.PROPOSALS, f"{name}_weight"], [f"{name}_flat"]),
                helper.make_node("Reshape", [f"{name}_flat", f"{name}_shape"], [name]),
            ]
            constants += [array(weights[name] * scale, f"{name}_weight"), array(np.array(shape), f"{name}_shape")]
        return nodes, constants

    def save(name: str, nodes: list, inputs: list, outputs: list, constants: list) -> Path:
        graph = helper.make_graph(nodes, name, inputs, outputs, constants)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
        model.ir_version = 10  # ONNX Runtime 1.21 reads no newer version.
        onnx.save(model, folder / f"{name}.onnx")
        return folder / f"{name}.onnx"

    image = value(surgery.INPUT, surgery.INPUT_SHAPE)
    outputs = [value(name, shape) for name, shape in helpers.OUTPUT_SHAPES.items()]
    nodes, constants = head(1.0)
    export = save(
        "export",
        [
            helper.make_node("TopK", ["scores", "count"], ["values", "indices"], axis=1),
            helper.make_node("Squeeze", ["indices", "batch"], ["rows"]),
            helper.make_node("Gather", ["boxes", "rows"], [surgery.PROPOSALS], axis=1),
            *nodes,
        ],
        [image],
        outputs,
        [
            array(scores[None], "scores"),
            array(boxes, "boxes"),
            array(np.array([queries]), "count"),
            array(np.array([0]), "batch"),
            *constants,
        ],
    )
    parts = {
        surgery.FEATURES: np.zeros(boundary[surgery.FEATURES], dtype=np.float32),
        surgery.SCORES: split_scores[None],
        surgery.BOXES: boxes,
    }
    backbone = save(
        "backbone",
        [helper.make_node("Identity", [f"{name}_value"], [name]) for name in parts],
        [image],
        [value(name, boundary[name]) for name in parts],
        [array(part, f"{name}_value") for name, part in parts.items()],
    )
    nodes, constants = head(1.01 if case == "different outputs" else 1.0)
    decoder_inputs = [value(name, boundary[name]) for name in (surgery.FEATURES, surgery.PROPOSALS)]
    decoder = save("decoder", nodes, decoder_inputs, outputs, constants)
    return [export, backbone, decoder]


@pytest.mark.parametrize("case", ["same", "tie", "different proposals", "different outputs"])
def test_split_graphs_must_reproduce_the_export(
    tmp_path, case, converter: ModuleType, helpers: ModuleType, load_script: Callable[[str], ModuleType]
):
    surgery = load_script("surgery")
    graphs = _split_fixture(helpers, surgery, tmp_path, case)
    sample = np.zeros(surgery.INPUT_SHAPE, dtype=np.float32)
    settings = {
        "tolerance": converter.SPLIT_TOLERANCE,
        "tied_score_gap": converter.TIED_SCORE_GAP,
        "rms_scaled_outputs": converter.RMS_SCALED_OUTPUTS,
    }
    if case in ("same", "tie"):
        helpers.compare_split_with_export(*graphs, sample, **settings)
    else:
        message = "different proposals" if case == "different proposals" else "dets"
        with pytest.raises((ValueError, AssertionError), match=message):
            helpers.compare_split_with_export(*graphs, sample, **settings)


@pytest.mark.parametrize("case", ["same", "tie", "different"])
def test_selection_allows_only_swaps_of_tied_proposals(case, converter: ModuleType, helpers: ModuleType):
    scores = np.linspace(1, 0, helpers.PROPOSAL_COUNT, dtype=np.float32)[None]
    indices = helpers.top_proposals(scores)
    np.testing.assert_array_equal(indices, np.arange(helpers.QUERY_COUNT)[None])
    if case == "tie":
        scores[0, 11] = scores[0, 10]
        indices[0, [10, 11]] = [11, 10]
    elif case == "different":
        # A proposal far below the selected ones.
        indices[0, 10] = helpers.QUERY_COUNT + 100
    if case == "different":
        with pytest.raises(ValueError, match="different proposals"):
            helpers.require_same_proposals(scores, helpers.top_proposals(scores), indices, converter.TIED_SCORE_GAP)
    else:
        helpers.require_same_proposals(scores, helpers.top_proposals(scores), indices, converter.TIED_SCORE_GAP)
