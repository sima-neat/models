"""Check the exported graphs, the CPU's files, and the comparison that guards them."""

from __future__ import annotations

import numpy as np
import pytest
from model_registry.model import conversion_outputs
from model_utils.onnx_graph import validate_export

POLICY_FILES = ["tokenizer.json", "token_embeddings.npy", "normalization.npz"]


def test_declared_outputs_are_the_components_and_the_policy_files(model_dir, load_script):
    surgery = load_script("surgery")

    assert conversion_outputs(model_dir) == [*(f"{name}.onnx" for name in surgery.COMPONENTS), *POLICY_FILES]


@pytest.mark.parametrize("change", ["entrypoint", "missing tokenizer"])
def test_validate_source_refuses_another_checkpoint(load_script, declared_source, change):
    convert = load_script("convert")
    convert.validate_source(declared_source)
    source = dict(declared_source)
    if change == "entrypoint":
        source["entrypoint"] = "config.json"
    else:
        source["files"] = [item for item in source["files"] if not item["path"].endswith("/tokenizer.json")]

    with pytest.raises(ValueError, match="Expected model.safetensors"):
        convert.validate_source(source)


@pytest.mark.parametrize("difference", [0.0, 0.01])
def test_conversion_publishes_nothing_when_the_actions_differ(
    tmp_path, model_dir, load_script, monkeypatch, difference
):
    convert = load_script("convert")
    graphs = conversion_outputs(model_dir)[:3]

    def export(_, directory):
        for name in graphs:
            (directory / name).touch()
        return [directory / name for name in graphs]

    def write_files(_, directory):
        np.save(directory / "token_embeddings.npy", np.zeros((3, 960), np.float32))
        for name in ("tokenizer.json", "normalization.npz"):
            (directory / name).touch()

    actions = np.zeros((3, 50, 32), np.float32)
    monkeypatch.setattr(convert, "prepare_model", export)
    monkeypatch.setattr(convert, "write_runtime_files", write_files)
    monkeypatch.setattr(convert, "policy_request", lambda *_: {})
    monkeypatch.setattr(convert, "policy_actions", lambda *_: actions)
    monkeypatch.setattr(convert, "run_graphs", lambda *_: iter(actions + difference))
    output = tmp_path / "converted"

    if difference:
        with pytest.raises(AssertionError, match="Not equal to tolerance"):
            convert.convert(tmp_path / "model.safetensors", output)
        assert not list(tmp_path.iterdir())
    else:
        convert.convert(tmp_path / "model.safetensors", output)
        assert sorted(path.name for path in output.iterdir()) == sorted(conversion_outputs(model_dir))


def test_converted_files_hold_what_the_components_and_the_cpu_read(converted, load_script):
    surgery = load_script("surgery")
    for component in surgery.COMPONENTS:
        graph = converted.with_name(f"{component}.onnx")
        validate_export(graph, surgery.INPUTS[component], surgery.OUTPUTS[component])

    embeddings = np.load(converted.with_name("token_embeddings.npy"), mmap_mode="r")
    assert embeddings.shape == (49_280, surgery.LLM_WIDTH) and embeddings.dtype == np.float32
    with np.load(converted.with_name("normalization.npz")) as statistics:
        shapes = {name: statistics[name].shape for name in statistics}
    assert shapes == {"state_mean": (8,), "state_std": (8,), "action_mean": (7,), "action_std": (7,)}
    assert converted.with_name("tokenizer.json").stat().st_size == 3_548_256
