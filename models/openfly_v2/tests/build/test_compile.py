import json
from pathlib import Path

from model_registry.artifact import verify_llima

# The instruction rows each profile compiles: the checkpoint's trained length by default, 356 with the text around
# the instruction, and the 64 that max_instruction_tokens sets.
INSTRUCTION_TOKENS = {"w8a16": 356, "w8a16_it64": 64}


def test_deployment_holds_the_policy_contract_and_the_recipe(compiled):
    deployment = Path(compiled) / "model" / "deployment"

    names = {item["path"] for item in verify_llima(deployment)}

    assert any(name.startswith("elf_files/") and name.endswith(".elf") for name in names)
    assert {
        "devkit/vla_config.json",
        "devkit/policy_contract.json",
        "devkit/tokenizer.json",
        "compile.sh",
        "config.py",
    } <= names


def test_contract_holds_the_profiles_environment_camera_and_instruction_rows(compiled, build_profile):
    contract = json.loads(
        (Path(compiled) / "model" / "deployment" / "devkit" / "policy_contract.json").read_text(encoding="utf-8")
    )

    (camera,) = contract["cameras"]
    assert contract["environment"] == "env_airsim_18"
    assert (camera["source_height"], camera["source_width"]) == (1080, 1920)
    assert contract["instruction"]["max_tokens"] == INSTRUCTION_TOKENS[build_profile]
    assert contract["actions"]["horizon"] == 12 and contract["actions"]["size"] == 4
