"""Check GR00T N1.7's compiled package: one MPK per component, its ELFs, and the files the CPU reads."""

import json
import sys

import pytest
from model_registry.fetch import sha256_file
from model_utils.compile import component_parameters


def test_package_holds_one_audited_mpk_per_component(compiled, load_script):
    surgery, helpers = load_script("surgery"), load_script("utils.compile_helpers")
    audit_mpk = load_script("utils.mpk_utils").audit_mpk
    outputs = json.loads((compiled / "compile-outputs.json").read_text(encoding="utf-8"))
    assert [output["component_id"] for output in outputs["outputs"]] == list(surgery.COMPONENTS)

    for output in outputs["outputs"]:
        component = output["component_id"]
        (archive,) = (compiled / component).glob("*_mpk.tar.gz")
        assert archive == compiled / output["mpk_path"]
        audit_mpk(
            archive,
            helpers.channels_last(surgery.INPUTS[component]),
            surgery.OUTPUTS[component],
            elf_count=len(surgery.component_parts()[component]),
        )
    names = ("normalization.npz", "step_modulation.npy", "token_embeddings.npy", "tokenizer.json")
    assert sorted(item["path"] for item in outputs["runtime_files"]) == [f"policy/{name}" for name in names]
    for item in outputs["runtime_files"]:
        assert sha256_file(compiled / item["path"])[0] == item["sha256"]


def test_compiled_shapes_put_only_the_image_channels_last(load_script):
    channels_last = load_script("utils.compile_helpers").channels_last
    shapes = {"image": [1, 3, 256, 128], "state": [1, 1, 8]}
    assert channels_last(shapes) == {"image": [1, 256, 128, 3], "state": [1, 1, 8]}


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


def test_quantization_rejects_other_precisions(load_script):
    quantize = load_script("quantize")
    with pytest.raises(ValueError, match="unsupported precision: w4a16"):
        quantize.quantization_config({"precision": "w4a16"})
