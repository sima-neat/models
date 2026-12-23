"""Small checks for conversion failures that a synthetic smoke input can miss."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version
from model_registry.model import load_model as load_metadata

OPSET = onnx_opset_version()


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


@pytest.fixture
def helpers(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("utils.convert_helpers")


@pytest.mark.parametrize("case", ["valid", "missing", "shape", "nan", "both_nan", "world_landmarks"])
def test_output_agreement(case, converter: ModuleType, helpers: ModuleType):
    rng = np.random.RandomState(0)
    expected = {name: rng.uniform(-1, 1, shape).astype(np.float32) for name, shape in converter.OUTPUT_SHAPES.items()}
    actual = {name: value + 1e-6 for name, value in expected.items()}
    if case == "missing":
        del actual["Identity_4"]
    elif case == "shape":
        actual["Identity"] = actual["Identity"][:, :-1]
    elif case == "nan":
        actual["Identity_1"][0, 0] = np.nan
    elif case == "both_nan":
        expected["Identity_1"][0, 0] = actual["Identity_1"][0, 0] = np.nan
    elif case == "world_landmarks":
        # One millimetre off in one world coordinate.
        actual["Identity_4"][0, 0] += 1e-3
    else:
        assert max(helpers.output_errors(expected, actual, converter.TOLERANCES).values()) < 2e-6
        return
    with pytest.raises(ValueError if case in ("missing", "nan", "both_nan") else AssertionError):
        helpers.output_errors(expected, actual, converter.TOLERANCES)


@pytest.mark.parametrize("case", ["valid", "opset", "order", "dtype", "shape"])
def test_fixed_onnx_interface(tmp_path, case, converter: ModuleType):
    helper = onnx.helper
    inputs, outputs = {converter.INPUT: converter.INPUT_SHAPE}, converter.OUTPUT_SHAPES
    values = [
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
        for name, shape in {**inputs, **outputs}.items()
    ]
    nodes = [
        helper.make_node("Constant", [], [value.name], value=onnx.numpy_helper.from_array(np.zeros(shape, np.float32)))
        for value, shape in zip(values[1:], outputs.values())
    ]
    if case == "order":
        values[1], values[2] = values[2], values[1]
    elif case == "dtype":
        values[0].type.tensor_type.elem_type = onnx.TensorProto.DOUBLE
    elif case == "shape":
        values[0].type.tensor_type.shape.dim[3].dim_value = 4
    graph = helper.make_graph(nodes, "fixture", values[:1], values[1:])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET + 1 if case == "opset" else OPSET)])
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    if case == "valid":
        converter.validate_export(path, inputs, outputs)
    else:
        with pytest.raises(ValueError):
            converter.validate_export(path, inputs, outputs)


def _numbered_export(path, scale, offset, unused=False):
    """A two-node export whose constants carry tf2onnx's run-dependent numbers, listed in reverse order of use."""
    helper = onnx.helper
    initializers = [
        onnx.numpy_helper.from_array(np.full((1, 3), 2, np.float32), scale),
        onnx.numpy_helper.from_array(np.full((1, 3), 1, np.float32), offset),
    ]
    if unused:
        initializers.append(onnx.numpy_helper.from_array(np.zeros(1, np.float32), "const_fold_opt__9"))
    graph = helper.make_graph(
        [helper.make_node("Add", ["x", offset], ["shifted"]), helper.make_node("Mul", ["shifted", scale], ["y"])],
        "tf2onnx",
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 3])],
        initializers,
        doc_string=f"converted from {path}",
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)]), path)


def test_repeated_conversions_name_constants_alike(tmp_path, helpers: ModuleType):
    first, second = tmp_path / "first.onnx", tmp_path / "second.onnx"
    _numbered_export(first, "const_fold_opt__2385", "Relu6__131_min__737")
    _numbered_export(second, "const_fold_opt__2085", "Relu6__333_min__1372")

    helpers.name_constants(first)
    helpers.name_constants(second)

    assert first.read_bytes() == second.read_bytes()
    model = onnx.load(first)
    assert model.graph.doc_string == ""
    assert [(node.op_type, list(node.input)) for node in model.graph.node] == [
        ("Add", ["x", "constant_0"]),
        ("Mul", ["shifted", "constant_1"]),
    ]
    assert [value.name for value in model.graph.initializer] == ["constant_0", "constant_1"]
    assert onnx.numpy_helper.to_array(model.graph.initializer[1]).tolist() == [[2, 2, 2]]


def test_name_constants_rejects_an_unused_initializer(tmp_path, helpers: ModuleType):
    path = tmp_path / "model.onnx"
    _numbered_export(path, "a", "b", unused=True)

    with pytest.raises(ValueError, match="1 initializers are not node inputs"):
        helpers.name_constants(path)


def test_conversion_checks_both_graphs_and_uses_the_declared_name(
    tmp_path: Path, converter: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "model.yaml").write_text("conversion: {outputs: [landmarks.onnx]}\n", encoding="utf-8")
    monkeypatch.setattr(converter, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(converter, "export_model", lambda source, export: export.touch())

    def prepare_model(export: Path, output_dir: Path) -> Path:
        output_dir.mkdir()
        return export.rename(output_dir / "prepared.onnx")

    monkeypatch.setattr(converter, "prepare_model", prepare_model)
    source = tmp_path / converter.TFLITE
    checked = []

    def compare_with_tflite(*graphs: Path, seeds: range, tolerances: dict[str, float]) -> dict[str, float]:
        assert (seeds, tolerances) == (converter.SEEDS, converter.TOLERANCES)
        checked.append([path.name for path in graphs])
        return {}

    def compare_with_export(*graphs: Path, seeds: range, tolerance: float) -> float:
        assert (seeds, tolerance) == (converter.SEEDS, converter.REWRITE_TOLERANCE)
        assert graphs[1].is_file(), "the rewritten graph is checked before it is published"
        checked.append([path.name for path in graphs])
        return 0.0

    monkeypatch.setattr(converter, "compare_with_tflite", compare_with_tflite)
    monkeypatch.setattr(converter, "compare_with_export", compare_with_export)

    output = converter.convert(source, tmp_path / "converted")

    assert checked == [[converter.TFLITE, "export.onnx"], ["export.onnx", "prepared.onnx"]]

    assert output == tmp_path / "converted" / "landmarks.onnx"
    assert output.is_file()


def test_converted_graph_keeps_the_five_outputs_without_channel_pads(
    converted: Path, load_script: Callable[[str], ModuleType]
):
    surgery = load_script("surgery")
    model = onnx.load(converted)
    onnx.checker.check_model(model, full_check=True)

    def shapes(values):
        return {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in values}

    require_onnx_opset_version(model)
    assert shapes(model.graph.input) == {surgery.INPUT: surgery.INPUT_SHAPE}
    assert list(shapes(model.graph.output).items()) == list(surgery.OUTPUT_SHAPES.items())
    producers = {node.output[0]: node.op_type for node in model.graph.node if node.output}
    assert {producers[name] for name in surgery.CHANNEL_PADS} == {"Conv"}


def test_source_must_be_the_pinned_tflite(model_dir: Path, converter: ModuleType):
    converter.validate_source(load_metadata(model_dir)["conversion"]["default"]["source"])
    with pytest.raises(ValueError, match="pose_landmark_heavy.tflite"):
        converter.validate_source(
            {
                "type": "file",
                "uri": "hf://models/Pictorial/mediapipe@main/modules/pose_landmark/pose_landmark_full.tflite",
            }
        )
