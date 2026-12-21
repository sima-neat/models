"""Support compile.py for Nemotron 3.5 ASR Streaming 320 ms: the process the encoder compiles in, the audit of its MPK,
and the files a build writes.

It handles paths and the MPK's manifest, and never a Model Compiler object.
"""

from __future__ import annotations

import json
import logging
import math
import multiprocessing
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from model_registry.fetch import sha256_file
from model_utils.compile import read_mpk_manifest
from surgery import FRONTEND_FILE, PROCESSOR_CONFIG_FILE, RUNTIME_CONFIG_FILE, TOKENIZER_FILE

NOTICE_FILE = "NOTICE.txt"
# The attribution the license asks a distribution to keep. model.yaml owns the values in braces.
NOTICE = """{display_name}
Original model: NVIDIA Corporation
{repository}
Revision: {revision}
License: {spdx} (https://openmdw.ai/license/1-1/)

This package optimizes the encoder graph and quantizes encoder, predictor, and joiner weights.
"""
# The only stages the MPK may run off the accelerator: a cast between float32 and BF16 at each encoder input and
# output, and the stage that hands the outputs on unchanged.
HOST_KERNELS = {"cast_transform", "pass_through"}
FLOAT32_BYTES = 4
BF16_BYTES = 2


def run_in_subprocess(target: Callable[..., None], **arguments: Any) -> None:
    """Run target in a new process and raise when it fails. target and its arguments must pickle."""
    name = target.__name__
    logging.info("Starting %s", name)

    process = multiprocessing.get_context("spawn").Process(name=name, target=run_worker, args=(target, arguments))
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{name} failed with exit code {process.exitcode}")

    logging.info("Completed %s", name)


def run_worker(target: Callable[..., None], arguments: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    try:
        target(**arguments)
    except SystemExit as error:
        # AFE reports a failed quantization or compilation by raising SystemExit(), which exits with code 0.
        raise RuntimeError(f"{target.__name__} stopped in AFE; the AFE log above names the cause") from error


def find_encoder_mpk(build_dir: Path) -> Path:
    """Return the one MPK the compiler wrote anywhere under build_dir."""
    archives = sorted(build_dir.rglob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one encoder MPK, found {len(archives)}")

    return archives[0]


def audit_mpk(
    archive: Path, inputs: dict[str, tuple[int, ...]], outputs: dict[str, tuple[int, ...]]
) -> dict[str, list[dict[str, Any]]]:
    """Require one MLA plugin between float32/BF16 casts and the encoder's interface; return its BF16 ports."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = manifest.get("plugins", [])
    mla_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() == "MLA"]
    host_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() in {"A65", "APU", "CPU"}]
    host_kernels = {plugin["config_params"].get("kernel") for plugin in plugins if plugin not in mla_plugins}
    if len(elfs) != 1 or len(mla_plugins) != 1 or shared_objects or host_plugins or not host_kernels <= HOST_KERNELS:
        raise RuntimeError(
            f"invalid encoder MPK: MLA={len(mla_plugins)}, ELF={len(elfs)}, host={len(host_plugins)}, "
            f"shared_objects={shared_objects}, "
            f"host stages={sorted(map(str, host_kernels))}, expected only {sorted(HOST_KERNELS)}"
        )

    public_inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    expected_inputs = {name: math.prod(shape) * FLOAT32_BYTES for name, shape in inputs.items()}
    if public_inputs != expected_inputs:
        raise RuntimeError(f"encoder MPK input interface mismatch: {public_inputs}, expected {expected_inputs}")

    return bf16_ports(plugins, mla_plugins[0], inputs, outputs)


def bf16_ports(
    plugins: list[dict[str, Any]],
    mla_plugin: dict[str, Any],
    inputs: dict[str, tuple[int, ...]],
    outputs: dict[str, tuple[int, ...]],
) -> dict[str, list[dict[str, Any]]]:
    """Return the MLA plugin's input and output ports, each required to hold its encoder tensor in BF16.

    The application feeds the MLA plugin BF16 tensors directly, so each port is returned with the name of the
    encoder tensor it carries, the shape the MPK lays it out in, and its size in bytes.
    """
    casts = [plugin for plugin in plugins if plugin["config_params"].get("kernel") == "cast_transform"]
    cast_to_bf16 = {port["name"]: plugin for plugin in casts for port in plugin["output_nodes"]}
    cast_from_bf16 = {port["name"]: plugin for plugin in casts for port in plugin["input_nodes"]}

    input_ports, output_ports = [], []
    for port in mla_plugin["input_nodes"]:
        cast = cast_to_bf16[port["name"]]
        parameters = cast["config_params"]["params"]
        name = cast["input_nodes"][0]["name"]
        if parameters["out_dtype"] != "bfloat16" or port["size"] != math.prod(inputs[name]) * BF16_BYTES:
            raise RuntimeError(f"encoder MPK input {name} is {parameters['out_dtype']} in {port['size']} bytes")
        input_ports.append({"name": name, "shape": parameters["output_shapes"][0], "bytes": port["size"]})

    # The MLA plugin returns its outputs in the encoder graph's order.
    for (name, shape), port in zip(outputs.items(), mla_plugin["output_nodes"], strict=True):
        parameters = cast_from_bf16[port["name"]]["config_params"]["params"]
        if parameters["in_dtype"] != "bfloat16" or port["size"] != math.prod(shape) * BF16_BYTES:
            raise RuntimeError(f"encoder MPK output {name} is {parameters['in_dtype']} in {port['size']} bytes")
        output_ports.append({"name": name, "shape": parameters["input_shapes"][0], "bytes": port["size"]})

    return {"inputs": input_ports, "outputs": output_ports}


def save_outputs(
    component_dir: Path,
    built: Path,
    ports: dict[str, list[dict[str, Any]]],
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

    ship_application_files(converted, component_dir, ports)
    write_notice(component_dir, metadata)
    write_compile_outputs(archive, runtime_files, metadata["id"], profile_id)

    return archive


def ship_application_files(
    converted: dict[str, Path], component_dir: Path, ports: dict[str, list[dict[str, Any]]]
) -> None:
    """Ship the converted files the application reads, with the encoder MPK's ports added to runtime_config.json."""
    for name in (TOKENIZER_FILE, PROCESSOR_CONFIG_FILE, FRONTEND_FILE):
        shutil.copyfile(converted[name], component_dir / name)

    config = json.loads(converted[RUNTIME_CONFIG_FILE].read_text(encoding="utf-8"))
    (component_dir / RUNTIME_CONFIG_FILE).write_text(json.dumps({**config, **ports}, indent=2) + "\n", encoding="utf-8")


def write_notice(component_dir: Path, metadata: dict[str, Any]) -> None:
    notice = NOTICE.format(
        display_name=metadata["display_name"],
        repository=metadata["upstream"]["repository"],
        revision=metadata["upstream"]["revision"],
        spdx=metadata["license"]["spdx"],
    )
    (component_dir / NOTICE_FILE).write_text(notice, encoding="utf-8")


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
