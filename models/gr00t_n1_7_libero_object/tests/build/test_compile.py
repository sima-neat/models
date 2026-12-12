from pathlib import Path

from model_registry.artifact import verify_llima


def test_deployment_holds_the_policy_contract_and_recorded_requests(compiled):
    deployment = Path(compiled) / "model" / "deployment"

    names = {item["path"] for item in verify_llima(deployment)}

    assert any(name.startswith("elf_files/") and name.endswith(".elf") for name in names)
    assert {
        "devkit/vla_config.json",
        "devkit/policy_contract.json",
        "devkit/tokenizer.json",
        "fixtures/fixtures.json",
        "compile.sh",
        "config.py",
    } <= names
