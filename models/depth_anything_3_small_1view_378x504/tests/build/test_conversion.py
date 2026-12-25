"""Conversion exports the original forward pass and publishes it as surgery.py rewrites it."""

from pathlib import Path

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model
from onnx import numpy_helper
from onnx.reference import ReferenceEvaluator

OPSET = onnx_opset_version()


def test_source_has_exact_weights_and_config(model_dir, load_script):
    converter = load_script("convert")
    source = load_model(model_dir)["conversion"]["default"]["source"]
    converter.validate_source(source)
    with pytest.raises(ValueError, match="file set"):
        converter.validate_source({**source, "files": source["files"][:-1]})


def test_cartesian_product_export_preserves_pair_order(load_script, tmp_path):
    torch = pytest.importorskip("torch")
    converter = load_script("convert")

    class Cartesian(torch.nn.Module):
        def forward(self, rows, columns):
            return torch.cartesian_prod(rows, columns)

    rows, columns = torch.tensor([2, 5, 9]), torch.tensor([4, 8])
    path = tmp_path / "cartesian.onnx"
    torch.onnx.register_custom_op_symbolic("aten::cartesian_prod", converter.cartesian_product, OPSET)
    try:
        torch.onnx.export(
            Cartesian(),
            (rows, columns),
            str(path),
            opset_version=OPSET,
            input_names=["rows", "columns"],
            output_names=["pairs"],
            dynamo=False,
        )
    finally:
        torch.onnx.unregister_custom_op_symbolic("aten::cartesian_prod", OPSET)
    (actual,) = ReferenceEvaluator(onnx.load(path)).run(None, {"rows": rows.numpy(), "columns": columns.numpy()})
    np.testing.assert_array_equal(actual, [[2, 4], [2, 8], [5, 4], [5, 8], [9, 4], [9, 8]])


def test_converted_graph_is_the_rewritten_static_onnx(converted: Path, load_script):
    surgery = load_script("surgery")
    model = onnx.load(converted)

    def shapes(values):
        return {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in values}

    assert converted.name == "model.onnx"
    surgery.validate_export(converted)
    assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", OPSET)]
    assert shapes(model.graph.input) == surgery.INPUT_SHAPES
    assert list(shapes(model.graph.output).items()) == list(surgery.OUTPUT_SHAPES.items())
    # The rewrites replace upstream camera assignment, packed QKV and the learned two-channel projection.
    assert not any(node.op_type == "ScatterND" for node in model.graph.node)
    assert sum(node.op_type == "Split" for node in model.graph.node) == surgery.BLOCKS
    assert not any(numpy_helper.to_array(value).shape == (2, 32, 1, 1) for value in model.graph.initializer)
