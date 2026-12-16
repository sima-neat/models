"""Checks of the converted vector estimator, vocoder and runtime data."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
from model_registry.model import load_model as load_metadata

MODEL_DIR = Path(__file__).resolve().parents[2]
# Supertone's graphs import opset 19, and surgery.py keeps it; nothing here exports at deps/manifest.json's opset.
OPSET = 19
RUNTIME_CONSTANTS = (
    "conditional_style_key",
    "unconditional_text",
    "unconditional_style_key",
    "unconditional_style_value",
)


def _shapes(values) -> dict[str, tuple[int, ...]]:
    return {value.name: tuple(d.dim_value for d in value.type.tensor_type.shape.dim) for value in values}


def test_source_must_be_the_supertone_onnx_file_set(load_script: Callable[[str], ModuleType]):
    converter = load_script("convert")
    source = load_metadata(MODEL_DIR)["conversion"]["default"]["source"]
    converter.validate_source(source)
    with pytest.raises(ValueError, match="file set"):
        converter.validate_source({**source, "files": source["files"][:1]})


def test_converted_files_are_both_graphs_and_the_runtime_data(
    converted: Path, load_script: Callable[[str], ModuleType]
):
    recipe = load_script("compile")
    runtime = load_script("runtime_inputs")
    estimator_name, vocoder_name, runtime_data_name = conversion_outputs(MODEL_DIR)
    assert converted.name == estimator_name
    graphs = {
        "vector_estimator": onnx.load(converted),
        "vocoder": onnx.load(converted.with_name(vocoder_name)),
    }
    for component_id, graph in graphs.items():
        onnx.checker.check_model(graph)
        assert {opset.domain: opset.version for opset in graph.opset_import} == {"": OPSET}, component_id
        contract = recipe.COMPONENTS[component_id]
        assert _shapes(graph.graph.input) == contract["inputs"], component_id
        assert _shapes(graph.graph.output) == contract["outputs"], component_id

    with np.load(converted.with_name(runtime_data_name)) as archive:
        assert sorted(archive.files) == sorted([runtime.ROPE_TABLE_KEY, *RUNTIME_CONSTANTS])
        runtime.validate_rope_bank(archive[runtime.ROPE_TABLE_KEY])
        for name in RUNTIME_CONSTANTS:
            assert archive[name].dtype == np.float32 and np.isfinite(archive[name]).all(), name
