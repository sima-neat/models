"""Audit the Cohere encoder and package its decoder and runtime assets for compile.py."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

from model_registry.fetch import sha256_file
from model_utils.compile import read_mpk_manifest
from surgery import COMPONENT_ID, INPUTS, RUNTIME_FILES

NOTICE_FILE = "NOTICE.txt"
# The attribution the package carries. The license text itself ships as the pinned `license` resource.
NOTICE = """Cohere Transcribe 2.0 Nano
Original model: Cohere Labs
License: Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0)

This package rewrites the encoder graph to end with the decoder's cross-attention keys and values, and quantizes
the encoder and decoder weights.
"""
# The stages the compiler adds around the MLA segment of a BF16 build: one cast from FP32 to BF16 for each
# input, one cast back for the output, and a pass-through that publishes an output.
HOST_KERNELS = {"cast_transform", "pass_through"}


def find_encoder_mpk(build_dir: Path) -> Path:
    """The compiler can write the MPK in a nested directory."""
    archives = sorted(build_dir.rglob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one encoder MPK, found {len(archives)}")
    return archives[0]


def audit_mpk(archive: Path, runtime_config: dict[str, Any]) -> None:
    """Require the whole encoder on one MLA segment, the host stages of a BF16 build and no other, and the FP32
    interface runtime_config.json declares."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = sorted(manifest.get("plugins", []), key=lambda item: item.get("sequence", 0))
    processors = [str(plugin.get("processor", "")).upper() for plugin in plugins]
    if len(elfs) != 1 or processors.count("MLA") != 1 or shared_objects or {"A65", "APU", "CPU"} & set(processors):
        raise RuntimeError(
            f"invalid MPK: {len(elfs)} ELF(s), plugins run on {processors}, shared_objects={shared_objects}"
        )

    host = [plugin.get("config_params", {}) for plugin in plugins if str(plugin.get("processor", "")).upper() != "MLA"]
    kernels = [str(stage.get("kernel", "")) for stage in host]
    casts = [stage.get("params", {}) for stage in host if stage.get("kernel") == "cast_transform"]
    to_bf16 = sum(cast.get("out_dtype") == "bfloat16" for cast in casts)
    from_bf16 = sum(cast.get("in_dtype") == "bfloat16" for cast in casts)
    if set(kernels) - HOST_KERNELS or (to_bf16, from_bf16) != (len(INPUTS), 1):
        raise RuntimeError(
            f"unexpected host stages {kernels}: {to_bf16} cast(s) to BF16 and {from_bf16} from BF16, "
            f"expected {len(INPUTS)} and 1"
        )

    inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    expected = {item["name"]: math.prod(item["shape"]) * 4 for item in runtime_config["inputs"]}
    if len(inputs) != len(manifest.get("input_nodes", [])) or inputs != expected:
        raise RuntimeError(f"MPK input interface {inputs}, expected {expected}")
    terminal = plugins[-1]
    outputs = [node.get("size") for node in terminal.get("output_nodes", [])]
    expected_outputs = [math.prod(item["shape"]) * 4 for item in runtime_config["outputs"]]
    if outputs != expected_outputs:
        raise RuntimeError(f"MPK output interface {outputs}, expected {expected_outputs}")


def save_outputs(
    output_dir: Path,
    built: Path,
    decoder: Path,
    converted: dict[str, Path],
    model_id: str,
    profile_id: str,
) -> Path:
    """Copy the checked files and record their hashes in compile-outputs.json."""
    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True)
    archive = component_dir / built.name
    shutil.copyfile(built, archive)
    shutil.copyfile(decoder, component_dir / decoder.name)
    for filename in RUNTIME_FILES:
        shutil.copyfile(converted[filename], component_dir / filename)
    (component_dir / NOTICE_FILE).write_text(NOTICE, encoding="utf-8")

    manifest = {
        "model_id": model_id,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": [
            {
                "component_id": COMPONENT_ID,
                "mpk_path": f"{COMPONENT_ID}/{archive.name}",
                "mpk_sha256": sha256_file(archive)[0],
            }
        ],
        "runtime_files": [
            {"path": f"{COMPONENT_ID}/{filename}", "sha256": sha256_file(archive.parent / filename)[0]}
            for filename in (decoder.name, *RUNTIME_FILES, NOTICE_FILE)
        ],
    }
    (output_dir / "compile-outputs.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    return archive
