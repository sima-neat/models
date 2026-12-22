"""Checks of the conversion's source pin, its comparison with the official graphs, and the graphs it publishes."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
from model_registry.model import load_model as load_metadata
from model_utils.onnx_graph import validate_export
from onnx import helper, numpy_helper

MODEL_DIR = Path(__file__).resolve().parents[2]


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


def test_source_must_be_the_authors_file_set(converter: ModuleType) -> None:
    converter.validate_source(load_metadata(MODEL_DIR)["conversion"]["default"]["source"])
    with pytest.raises(ValueError, match="authors' ONNX file set"):
        converter.validate_source(
            {
                "type": "file_set",
                "entrypoint": "efficientsam_s_encoder.onnx",
                "files": [{"path": "efficientsam_s_encoder.onnx"}, {"path": "efficientsam_s_decoder.onnx"}],
            }
        )


def _shifted_encoder(path: Path, shift: float) -> Path:
    """An encoder stand-in that returns its image plus shift, with the static encoder's interface names."""
    graph = helper.make_graph(
        [helper.make_node("Add", ["batched_images", "shift"], ["image_embeddings"])],
        "encoder",
        [helper.make_tensor_value_info("batched_images", onnx.TensorProto.FLOAT, [1, 3, 1024, 1024])],
        [helper.make_tensor_value_info("image_embeddings", onnx.TensorProto.FLOAT, [1, 3, 1024, 1024])],
        [numpy_helper.from_array(np.asarray(shift, np.float32), "shift")],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), path)
    return path


def test_encoder_comparison_fails_beyond_its_tolerance(tmp_path: Path, converter: ModuleType) -> None:
    official = _shifted_encoder(tmp_path / "official.onnx", 0.0)
    tolerance = converter.ENCODER_TOLERANCE

    difference = converter.compare_encoder(official, _shifted_encoder(tmp_path / "close.onnx", tolerance / 2))
    assert difference == pytest.approx(tolerance / 2, rel=1e-2)
    with pytest.raises(AssertionError):
        converter.compare_encoder(official, _shifted_encoder(tmp_path / "far.onnx", tolerance * 2))


def test_converted_graphs_are_static_with_the_component_interface(
    converted: Path, load_script: Callable[[str], ModuleType]
) -> None:
    """The conversion stage's real outputs: the static graph of each component, at the official opset, with the
    interface compile.py and the package read."""
    surgery = load_script("surgery")
    encoder_name, decoder_name = conversion_outputs(MODEL_DIR)
    assert converted.name == encoder_name

    graphs = {"image_encoder": converted, "prompt_decoder": converted.with_name(decoder_name)}
    for component_id, path in graphs.items():
        interface = surgery.COMPONENT_GRAPHS[component_id]
        validate_export(path, interface["inputs"], interface["outputs"])

    # surgery.py rewrites every one-group normalization of the decoder, which the MLA cannot run.
    decoder = onnx.load(graphs["prompt_decoder"])
    assert "InstanceNormalization" not in {node.op_type for node in decoder.graph.node}
