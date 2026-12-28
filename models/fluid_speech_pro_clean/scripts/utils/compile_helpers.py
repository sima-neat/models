"""Support compile.py for Fluid Speech Pro's clean mode: the audit of the encoder MPK and the files a build writes.

It handles paths and the MPK's manifest, and never a Model Compiler object.
"""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from model_registry.fetch import sha256_file
from model_utils.compile import read_mpk_manifest
from surgery import INPUTS, RUNTIME_FILES, Window

NOTICE_FILE = "NOTICE.txt"
# The attribution the package carries, as the upstream NOTICE asks. The license text and that NOTICE ship as the
# pinned `license` and `notice` resources.
NOTICE = """Fluid Speech Pro, clean mode
Original model: FluidVoice
{repository}
Revision: {revision}
License: CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)

Built on NVIDIA Parakeet TDT 0.6B v3 (https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), CC BY 4.0, NVIDIA
Corporation, and Moondream Parakeet Ultra (https://huggingface.co/moondream/parakeet-ultra), CC BY 4.0, Moondream.
Attribution: {attribution}

This package folds clean mode's adapter into the weights, optimizes the encoder graph, and quantizes encoder,
predictor, and joiner weights.
"""
# The stages the compiler adds around the MLA segment of a BF16 build: one cast from FP32 to BF16 for each
# input, one cast back for the output, and a pass-through that publishes an output.
HOST_KERNELS = {"cast_transform", "pass_through"}


def find_encoder_mpk(build_dir: Path) -> Path:
    """Return the one MPK the compiler wrote anywhere under build_dir."""
    archives = sorted(build_dir.rglob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one encoder MPK, found {len(archives)}")

    return archives[0]


def audit_mpk(archive: Path, window: Window) -> None:
    """Require the whole encoder on one MLA segment, the host stages of a BF16 build and no other, and the
    declared FP32 interface."""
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
    expected = {name: math.prod(shape) * 4 for name, shape in window.input_shapes.items()}
    if inputs != expected:
        raise RuntimeError(f"MPK input interface {inputs}, expected {expected}")

    terminal = plugins[-1] if plugins else {}
    outputs = [node.get("size") for node in terminal.get("output_nodes", [])]
    if outputs != [math.prod(window.output_shape) * 4]:
        raise RuntimeError(f"MPK output interface {outputs}, expected {[math.prod(window.output_shape) * 4]}")


def save_outputs(
    component_dir: Path,
    built: Path,
    cpu_graphs: Sequence[Path],
    converted: dict[str, Path],
    runtime_files: Sequence[str],
    metadata: dict[str, Any],
    profile_id: str,
) -> Path:
    """Write the package to component_dir and compile-outputs.json beside it, and return the copied encoder MPK."""
    component_dir.mkdir(parents=True)
    archive = component_dir / built.name
    shutil.copyfile(built, archive)
    for graph in cpu_graphs:
        shutil.copyfile(graph, component_dir / graph.name)

    # The application reads these converted files, which ship unchanged.
    for name in RUNTIME_FILES:
        shutil.copyfile(converted[name], component_dir / name)

    notice = NOTICE.format(**metadata["upstream"], attribution=metadata["license"]["attribution"])
    (component_dir / NOTICE_FILE).write_text(notice, encoding="utf-8")
    write_compile_outputs(archive, runtime_files, metadata["id"], profile_id)

    return archive


def write_compile_outputs(archive: Path, runtime_files: Sequence[str], model_id: str, profile_id: str) -> None:
    """Write <output_dir>/compile-outputs.json, which records the encoder MPK and each runtime file beside it."""
    component_dir = archive.parent
    component_id = component_dir.name
    manifest = {
        "model_id": model_id,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": [
            {
                "component_id": component_id,
                "mpk_path": f"{component_id}/{archive.name}",
                "mpk_sha256": sha256_file(archive)[0],
            }
        ],
        "runtime_files": [
            {"path": f"{component_id}/{name}", "sha256": sha256_file(component_dir / name)[0]} for name in runtime_files
        ],
    }
    (component_dir.parent / "compile-outputs.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
