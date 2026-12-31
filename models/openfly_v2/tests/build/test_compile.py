"""Check OpenFlyV2's quantization and the three compiled packages."""

from __future__ import annotations

import json
import sys
import tarfile

import pytest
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


def test_each_elf_is_named_after_its_graph(load_script, tmp_path, monkeypatch):
    compiler, surgery = load_script("compile"), load_script("surgery")
    graphs = [name for component in surgery.COMPONENTS for name in surgery.parts(component)]
    # CI passes files whose names are hashes of their content.
    converted = {}
    for index, name in enumerate(
        [*[f"{graph}.onnx" for graph in graphs], *load_script("utils.compile_helpers").POLICY_FILES]
    ):
        converted[name] = tmp_path / f"{index:064x}"
        converted[name].touch()

    def run(target, build_dir, **options):
        target(build_dir=build_dir, **options)
        build_dir.mkdir()
        (build_dir / f"{options['name']}_mpk.tar.gz").touch()

    merged = {}
    monkeypatch.setattr(compiler, "run_in_subprocess", run)
    monkeypatch.setattr(compiler, "merge_mpks", lambda mpks, path, *shapes: merged.update({path: mpks}) or path.touch())

    compiler.compile_model(converted, tmp_path / "output", "w8a16")

    named = {call.kwargs["model_name"] for call in compiler.load_model.return_value.quantize.call_args_list}
    assert named == {f"openfly_v2_{graph}" for graph in graphs}
    # Neat runs the ELFs of a component in the order of the merged MPKs.
    order = [mpk.name for mpks in merged.values() for mpk in mpks]
    assert order == [f"openfly_v2_{graph}_mpk.tar.gz" for graph in graphs]


def test_each_package_runs_on_the_mla_with_the_policys_tensors(compiled, load_script):
    surgery, compile_helpers = load_script("surgery"), load_script("utils.compile_helpers")
    audit_mpk = load_script("utils.mpk_utils").audit_mpk

    for component in surgery.COMPONENTS:
        (archive,) = (compiled / component).glob(f"*_{component}_mpk.tar.gz")
        interface = (compile_helpers.channels_last(shapes[component]) for shapes in (surgery.INPUTS, surgery.OUTPUTS))
        audit_mpk(archive, *interface, elf_count=len(surgery.parts(component)))
        # inference.py passes its tensors by position, in this order.
        with tarfile.open(archive) as tar:
            manifest = json.load(tar.extractfile(archive.name.replace(".tar.gz", ".json")))
        assert [node["name"] for node in manifest["input_nodes"]] == list(surgery.INPUTS[component])


def test_package_lists_the_files_the_policy_reads(compiled):
    manifest = json.loads((compiled / "compile-outputs.json").read_text())

    paths = {item["path"] for item in manifest["runtime_files"]}

    names = ("tokenizer.json", "token_embeddings.npy", "normalization.npz", "motion_prior.npz")
    assert paths == {f"policy/{name}" for name in names}
    assert all((compiled / path).is_file() for path in paths)
