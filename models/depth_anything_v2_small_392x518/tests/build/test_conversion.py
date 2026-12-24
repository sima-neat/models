"""Checks of the conversion that folds the official Depth Anything V2 Small ONNX to 392x518 and batches its attention
projections."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
from onnx import helper, numpy_helper

# The official export's opset, which surgery.py keeps.
OFFICIAL_OPSET = 14


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


def _depth_model(path: Path, scale: float) -> Path:
    """A stand-in with the model's interface: the channel mean of the image, scaled."""
    nodes = [
        helper.make_node("ReduceMean", ["pixel_values"], ["means"], axes=[1], keepdims=0),
        helper.make_node("Mul", ["means", "scale"], ["predicted_depth"]),
    ]
    graph = helper.make_graph(
        nodes,
        "depth",
        [helper.make_tensor_value_info("pixel_values", onnx.TensorProto.FLOAT, [1, 3, 392, 518])],
        [helper.make_tensor_value_info("predicted_depth", onnx.TensorProto.FLOAT, [1, 392, 518])],
        [numpy_helper.from_array(np.float32(scale), "scale")],
    )
    # onnxruntime==1.21.1 accepts up to IR 10, while onnx==1.22.0 defaults higher.
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", OFFICIAL_OPSET)], ir_version=10), path)
    return path


@pytest.mark.parametrize(("case", "scale"), [("valid", 1 + 1e-7), ("mismatch", 2.0)])
def test_comparison_with_the_official_graph(tmp_path, converter: ModuleType, case: str, scale: float):
    official = _depth_model(tmp_path / "official.onnx", 1.0)
    rewritten = _depth_model(tmp_path / "rewritten.onnx", scale)

    if case == "valid":
        assert converter.compare_with_official(official, rewritten) < converter.ATOL
    else:
        with pytest.raises(AssertionError, match="Not equal to tolerance"):
            converter.compare_with_official(official, rewritten)


def test_converted_graphs_are_folded_and_one_batches_its_projections(
    converted: Path, model_dir: Path, load_script: Callable[[str], ModuleType]
):
    surgery = load_script("surgery")
    folded_name, batched_name = conversion_outputs(model_dir)
    graphs = {name: onnx.load(converted.with_name(name)) for name in (folded_name, batched_name)}

    def shapes(values):
        return {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in values}

    for model in graphs.values():
        onnx.checker.check_model(model, full_check=True)
        assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", OFFICIAL_OPSET)]
        assert shapes(model.graph.input) == {surgery.INPUT: surgery.INPUT_SHAPE}
        assert shapes(model.graph.output) == {surgery.OUTPUT: surgery.OUTPUT_SHAPE}
        assert not {node.op_type for node in model.graph.node} & {"Shape", "ScatterND", "Range", "Where"}
        projections = [node for node in model.graph.node if any(".attn.proj.bias" in name for name in node.input)]
        assert [node.op_type for node in projections] == ["Add"] * 12
    batched = {name: [node for node in model.graph.node if "/batched/" in node.name] for name, model in graphs.items()}
    assert converted.name == folded_name
    assert batched[folded_name] == []
    assert [node.op_type for node in batched[batched_name]] == ["Reshape", "MatMul", "Add"] * 12


def test_source_must_be_the_official_onnx(converter: ModuleType, declared_source: dict):
    converter.validate_source(declared_source)
    with pytest.raises(ValueError, match="model.onnx"):
        converter.validate_source(
            {
                "type": "file",
                "uri": "hf://models/onnx-community/depth-anything-v2-small@4472b7362082ad9968fee890ca0f1e5aca36b93d/"
                "onnx/model_fp16.onnx",
            }
        )
