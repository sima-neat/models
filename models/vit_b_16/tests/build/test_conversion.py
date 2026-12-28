"""Checks of the conversion that fuses the official ViT-B/16 ONNX's attention projections."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper

# The official export's opset, which surgery.py keeps.
OFFICIAL_OPSET = 14


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


def _classifier(path: Path, weight: np.ndarray) -> Path:
    """A stand-in with the model's interface: the image's channel means through one linear layer."""
    nodes = [
        helper.make_node("ReduceMean", ["pixel_values"], ["means"], axes=[2, 3], keepdims=0),
        helper.make_node("MatMul", ["means", "weight"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes,
        "classifier",
        [helper.make_tensor_value_info("pixel_values", onnx.TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, [1, 1000])],
        [numpy_helper.from_array(weight, "weight")],
    )
    # onnxruntime==1.21.1 accepts up to IR 10, while onnx==1.22.0 defaults higher.
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", OFFICIAL_OPSET)], ir_version=10), path)
    return path


@pytest.mark.parametrize(("case", "shift"), [("valid", 1e-7), ("mismatch", 1.0)])
def test_comparison_with_the_official_graph(tmp_path, converter: ModuleType, case: str, shift: float):
    weight = np.random.default_rng(0).normal(0, 1, (3, 1000)).astype(np.float32)
    official = _classifier(tmp_path / "official.onnx", weight)
    fused = _classifier(tmp_path / "fused.onnx", weight + np.float32(shift))

    if case == "valid":
        assert converter.compare_with_official(official, fused) < converter.TOLERANCE
    else:
        with pytest.raises(AssertionError, match="Not equal to tolerance"):
            converter.compare_with_official(official, fused)


def test_converted_graph_fuses_each_blocks_projections(converted: Path, load_script: Callable[[str], ModuleType]):
    surgery = load_script("surgery")
    model = onnx.load(converted)
    onnx.checker.check_model(model, full_check=True)

    def shapes(values):
        return {value.name: [d.dim_param or d.dim_value for d in value.type.tensor_type.shape.dim] for value in values}

    splits = [node.name for node in model.graph.node if node.op_type == "Split"]
    assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", OFFICIAL_OPSET)]
    assert shapes(model.graph.input) == {surgery.INPUT: ["batch_size", "num_channels", "height", "width"]}
    assert shapes(model.graph.output) == {surgery.OUTPUT: ["batch_size", 1000]}
    assert splits == [f"/vit/encoder/layer.{layer}/attention/attention/qkv/Split" for layer in range(surgery.LAYERS)]


def test_source_must_be_the_official_onnx(converter: ModuleType, declared_source: dict):
    converter.validate_source(declared_source)
    with pytest.raises(ValueError, match="model.onnx"):
        converter.validate_source(
            {
                "type": "file",
                "uri": "hf://models/onnx-community/vit-base-patch16-224-ONNX@cbd8c61cf91321b8dc986b5cbf84af9db7eac1a7/"
                "onnx/model_fp16.onnx",
            }
        )
