"""Check the compiled model package against its declared interface."""

from __future__ import annotations

import math
from pathlib import Path

from model_utils.compile import read_mpk_manifest
from surgery import INPUT_SHAPES


def audit_mpk(archive: Path) -> None:
    """Require one MLA segment, no host-compute library, and both full-resolution output maps."""
    names, manifest = read_mpk_manifest(archive)
    plugins = sorted(manifest["plugins"], key=lambda plugin: plugin["sequence"])
    processors = [str(plugin.get("processor", "")).upper() for plugin in plugins]
    if processors.count("MLA") != 1 or set(processors) - {"MLA", "EV74"}:
        raise RuntimeError(f"expected one MLA segment and I/O transforms, found {processors}")
    if len([name for name in names if name.endswith(".elf")]) != 1 or any(".so" in name for name in names):
        raise RuntimeError("expected one ELF without host-compute libraries")
    expected_input = math.prod(INPUT_SHAPES["image"]) * 4
    if [(value["name"], value["size"]) for value in manifest["input_nodes"]] != [("image", expected_input)]:
        raise RuntimeError("unexpected MPK image input")
    output_size = expected_input // 3
    if [value["size"] for value in plugins[-1]["output_nodes"]] != [output_size, output_size]:
        raise RuntimeError("expected two float32 output maps")
