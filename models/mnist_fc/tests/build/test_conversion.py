from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from onnx import helper, numpy_helper


@pytest.fixture
def surgery(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("surgery")


def _export(path: Path, operators: list[str], hidden: int = 16) -> Path:
    """An MLP with random weights in the export's form: normalized pixels in, probabilities out."""
    rng = np.random.default_rng(0)
    nodes, initializers, value, width = [], [], "pixels", 784
    widths = iter([hidden, hidden, 10])
    for index, operator in enumerate(operators):
        inputs, attributes = [value], {}
        value = "probabilities" if index == len(operators) - 1 else f"value_{index}"
        if operator == "Gemm":
            size = next(widths)
            weights = rng.normal(0, 0.05, (size, width)).astype(np.float32)
            bias = rng.normal(0, 0.05, size).astype(np.float32)
            initializers += [numpy_helper.from_array(weights, f"w{index}"), numpy_helper.from_array(bias, f"b{index}")]
            inputs += [f"w{index}", f"b{index}"]
            attributes = {"transB": 1}
            width = size
        nodes.append(helper.make_node(operator, inputs, [value], **attributes))
    graph = helper.make_graph(
        nodes,
        "export",
        [helper.make_tensor_value_info("pixels", onnx.TensorProto.FLOAT, [1, 784])],
        [helper.make_tensor_value_info("probabilities", onnx.TensorProto.FLOAT, [1, 10])],
        initializers,
    )
    # onnxruntime==1.21.1 accepts up to IR 10, while onnx==1.22.0 defaults higher.
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", onnx_opset_version())], ir_version=10), path
    )
    return path


def test_rewritten_graph_equals_the_export(tmp_path: Path, surgery: ModuleType) -> None:
    pytest.importorskip("onnxruntime")
    from model_utils.onnx_graph import open_session

    exported = _export(tmp_path / "export.onnx", surgery.OPERATORS)
    rewritten = surgery.prepare_model(exported, tmp_path)

    assert [node.op_type for node in onnx.load(rewritten).graph.node] == ["Conv", "Relu", "Conv", "Relu", "Conv"]
    before, after = open_session(exported), open_session(rewritten)
    for image in np.random.default_rng(1).random((5, *surgery.INPUT_SHAPE), dtype=np.float32):
        # The checkpoint's MNIST normalization, written out so a wrong constant in surgery.py fails.
        pixels = ((image - 0.1307) / 0.3081).reshape(1, 784).astype(np.float32)
        logits = after.run(["logits"], {"image": image})[0].ravel()
        probabilities = np.exp(logits - logits.max())
        expected = before.run(None, {"pixels": pixels})[0].ravel()
        np.testing.assert_allclose(probabilities / probabilities.sum(), expected, rtol=1e-4)


def test_surgery_rejects_another_network(tmp_path: Path, surgery: ModuleType) -> None:
    exported = _export(tmp_path / "export.onnx", ["Gemm", "Relu", "Gemm", "Softmax"])

    with pytest.raises(ValueError, match="expected the operators"):
        surgery.prepare_model(exported, tmp_path)


def test_source_must_pin_the_checkpoint_and_its_code(
    load_script: Callable[[str], ModuleType], declared_source: dict
) -> None:
    converter = load_script("convert")
    converter.validate_source(declared_source)

    with pytest.raises(ValueError, match="Expected the Hugging Face file set"):
        converter.validate_source({**declared_source, "files": declared_source["files"][:2]})


def test_converted_onnx_keeps_the_interface(converted: Path, load_script: Callable[[str], ModuleType]) -> None:
    converter = load_script("convert")
    converter.validate_export(
        converted,
        {converter.INPUT: converter.INPUT_SHAPE},
        {converter.OUTPUT: converter.OUTPUT_SHAPE},
    )
