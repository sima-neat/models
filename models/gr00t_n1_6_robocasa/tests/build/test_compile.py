"""Check GR00T N1.6's quantization, how its parts are joined and the three compiled packages."""

from __future__ import annotations

import json
import sys
from functools import partial

import pytest
from model_registry.model import conversion_outputs
from model_utils.compile import component_parameters


@pytest.mark.parametrize("component", ["vision", "llm", "action_expert"])
def test_w8a16_scales_each_token_and_needs_no_calibration(load_script, model_dir, component):
    quantize = load_script("quantize")
    defines = sys.modules["afe.apis.defines"]

    quantize.quantization_config(component_parameters(model_dir, "w8a16", component))

    options = defines.QuantizationParams.call_args.kwargs
    assert options["calibration_method"] is defines.SkipCalibration.return_value
    assert options["activation_quantization_scheme"] is defines.bfloat16_scheme.return_value
    assert defines.quantization_scheme.call_args.kwargs == {"asymmetric": False, "per_channel": True, "bits": 8}
    assert options["per_token_quant"] is True


def test_the_policy_and_the_graphs_agree_on_their_sizes(load_script):
    pytest.importorskip("cv2")
    surgery, policy = load_script("surgery"), load_script("inference").Gr00t_N1_6_Robocasa
    names = ("COMPONENTS", "IMAGE_SIZE", "PADDED_PROMPT_TOKENS", "PADDED_TEXT_TOKENS", "MASK_VALUE")

    for name in (*names, "ACTION_HORIZON", "PADDED_VALUES"):
        assert getattr(policy, name) == getattr(surgery, name), name
    assert len(policy.CAMERAS) == surgery.CAMERAS


@pytest.fixture
def compile_with(load_script, model_dir, tmp_path, monkeypatch):
    """Runs compile_model() with a compiler that writes the graph's name, except for the graphs in failing."""
    compile_script, surgery = load_script("compile"), load_script("surgery")
    channels_last = load_script("utils.compile_helpers").channels_last
    converted = {name: tmp_path / name for name in conversion_outputs(model_dir)}
    for path in converted.values():
        path.write_text(path.name)

    def run_in_subprocess(target, *, graph, name, build_dir, parameters, failing):
        assert target is compile_script.compile_part and parameters == {"precision": "w8a16"}
        if graph.name in failing:
            raise RuntimeError("compile_part failed with exit code 1")
        build_dir.mkdir()
        (build_dir / f"{name}_mpk.tar.gz").write_text(graph.name)

    def merge_mpks(parts, destination, inputs, outputs):
        (component,) = (name for name in surgery.COMPONENTS if destination.name.endswith(f"_{name}_mpk.tar.gz"))
        layers = surgery.PARTS[component]
        assert [part.read_text() for part in parts] == [surgery.graph_name(component, part) for part in layers]
        assert list(parts.values()) == [list(surgery.part_interface(component, part)[1]) for part in layers]
        # inference.py passes the tensors by position.
        assert list(inputs.items()) == list(channels_last(surgery.INPUTS[component]).items())
        assert list(outputs.items()) == list(channels_last(surgery.OUTPUTS[component]).items())
        destination.write_text(component)

    def run(failing: tuple[str, ...] = ()):
        monkeypatch.setattr(compile_script, "run_in_subprocess", partial(run_in_subprocess, failing=failing))
        monkeypatch.setattr(compile_script, "merge_mpks", merge_mpks)
        compile_script.compile_model(converted, tmp_path / "build", "w8a16")
        return tmp_path / "build"

    return run


def test_the_parts_of_each_component_join_in_run_order(compile_with, load_script):
    build = compile_with()

    outputs = json.loads((build / "compile-outputs.json").read_text())["outputs"]
    joined = {item["component_id"]: (build / item["mpk_path"]).read_text() for item in outputs}
    assert joined == {component: component for component in load_script("surgery").COMPONENTS}
    assert (build / "policy" / "normalization.npz").read_text() == "normalization.npz"


def test_shapes_move_the_channels_of_images_keys_and_values_last(load_script):
    channels_last = load_script("utils.compile_helpers").channels_last

    assert channels_last({"image": [1, 3, 252, 252], "keys_values": [1, 48, 128, 112], "state": [1, 1, 128]}) == {
        "image": [1, 252, 252, 3],
        "keys_values": [1, 128, 112, 48],
        "state": [1, 1, 128],
    }


def test_a_part_that_does_not_compile_is_named_and_leaves_no_package(compile_with, tmp_path):
    with pytest.raises(RuntimeError, match="failed on gr00t_n1_6_robocasa_w8a16_llm_2"):
        compile_with(failing=("llm_2.onnx",))

    assert not (tmp_path / "build").exists()


def test_each_package_runs_its_parts_on_the_mla(compiled, load_script):
    surgery, helpers = load_script("surgery"), load_script("utils.compile_helpers")
    audit_mpk = load_script("utils.mpk_utils").audit_mpk

    for component in surgery.COMPONENTS:
        (archive,) = (compiled / component).glob(f"*_{component}_mpk.tar.gz")
        inputs, outputs = (helpers.channels_last(shapes[component]) for shapes in (surgery.INPUTS, surgery.OUTPUTS))
        audit_mpk(archive, inputs, outputs, elf_count=len(surgery.PARTS[component]))


def test_package_lists_the_files_the_policy_reads(compiled):
    manifest = json.loads((compiled / "compile-outputs.json").read_text())

    paths = {item["path"] for item in manifest["runtime_files"]}

    names = ("tokenizer.json", "token_embeddings.npy", "normalization.npz", "step_modulation.npy")
    assert paths == {f"policy/{name}" for name in names}
    assert all((compiled / path).is_file() for path in paths)
