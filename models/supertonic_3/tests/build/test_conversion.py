"""Checks of the converted vector estimator, vocoder and runtime data."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
from model_registry.model import load_model as load_metadata
from onnx import TensorProto, helper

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


def _vocoder(path: Path, latent_shape: list[int], output_shape: list[int], nodes: list[onnx.NodeProto]) -> Path:
    graph = helper.make_graph(
        nodes,
        "vocoder",
        [helper.make_tensor_value_info("latent", TensorProto.FLOAT, latent_shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, output_shape)],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=8), path)
    return path


@pytest.mark.parametrize("change", [None, "gain", "frame order"])
def test_vocoder_check_reads_the_frames_as_one_waveform_within_the_tolerance(
    tmp_path: Path, load_script: Callable[[str], ModuleType], change: str | None
):
    pytest.importorskip("onnxruntime")
    convert = load_script("convert")
    samples = 144 * 192
    source = _vocoder(
        tmp_path / "source.onnx", [1, 144, 192], [1, samples], [helper.make_node("Flatten", ["latent"], ["output"])]
    )
    # Channels last, these frames hold the source's waveform in order. The other permutation swaps the two axes.
    permutation, shape = (
        ([0, 1, 2, 3], [1, 144, 1, 192]) if change == "frame order" else ([0, 3, 2, 1], [1, 192, 1, 144])
    )
    gain = helper.make_node("Constant", [], ["gain"], value_float=1.0001 if change == "gain" else 1.0)
    nodes = [
        helper.make_node("Transpose", ["latent"], ["frames"], perm=permutation),
        gain,
        helper.make_node("Mul", ["frames", "gain"], ["output"]),
    ]
    derived = _vocoder(tmp_path / "derived.onnx", [1, 144, 1, 192], shape, nodes)
    arguments = {"length": convert.VOCODER_LENGTH, "seed": convert.SEED, "tolerance": convert.VOCODER_TOLERANCE}

    if change is None:
        assert convert.compare_vocoder(source, derived, **arguments)["max_absolute_error"] == 0
    else:
        with pytest.raises(ValueError, match="derived vocoder departs from the source"):
            convert.compare_vocoder(source, derived, **arguments)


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
