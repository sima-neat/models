"""Check the compiled model package against its declared interface."""

from __future__ import annotations

import math
from pathlib import Path

from model_utils.compile import read_mpk_manifest
from surgery import INPUT, INTERFACE

# MPK manifests record each public tensor's size in bytes, and the MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INTERFACE[INPUT]) * 4}


def audit_mpk(archive: Path) -> None:
    """Require one MLA plugin, no CPU plugins and the model's input."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = manifest.get("plugins", [])
    mla_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() == "MLA"]
    host_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() in {"A65", "APU", "CPU"}]
    if len(elfs) != 1 or len(mla_plugins) != 1 or shared_objects or host_plugins:
        raise RuntimeError(
            f"invalid MPK: MLA={len(mla_plugins)}, ELF={len(elfs)}, host={len(host_plugins)}, "
            f"shared_objects={shared_objects}"
        )
    inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    if inputs != INPUT_BYTES:
        raise RuntimeError(f"MPK input interface mismatch: {inputs}")
