#!/usr/bin/env python3
"""Quantize Mask2Former's sixteen converted graphs and compile each into a Modalix MPK.

compile.py takes one --model per conversion output: the graphs convert.py published, one per component
(surgery.py). Every component builds with BF16 weights and activations, which need no calibration, so the build
reads no dataset. Each component quantizes and compiles in its own process, so the compiler's memory returns to the
system between them. Each MPK is audited: one MLA segment, no host code, and the component's declared float32
interface. compile-outputs.json records every MPK and graph. The log states each component's peak memory, which is
the evidence for how many components the model needs on a compile runner.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import resource
import shutil
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from afe.apis.defines import QuantizationParams, SkipCalibration, bfloat16_scheme, gen2_target
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from model_registry.compile_script import compiler_log_level, parse_arguments, read_mpk_manifest
from model_registry.fetch import sha256_file
from model_registry.model import load_model as load_metadata
from surgery import COMPONENTS, INTERFACES

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "mask2former_swin_t_coco"
# The terminal EV74 plugin only converts the MLA result to the float32 interface.
OUTPUT_KERNELS = {"pass_through", "cast_transform", "dequantization_transform"}


def _component_parameters(profile_id: str) -> dict[str, dict[str, Any]]:
    profiles = [profile for profile in load_metadata(MODEL_DIR)["build_profiles"] if profile["id"] == profile_id]
    if len(profiles) != 1:
        raise ValueError(f"model.yaml declares no build profile {profile_id!r}")
    parameters = {binding["id"]: binding["parameters"] for binding in profiles[0]["components"]}
    if list(parameters) != COMPONENTS:
        raise ValueError(f"build profile {profile_id} must bind {', '.join(COMPONENTS)} in order")
    return parameters


def quantization(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for a component's precision."""
    precision = parameters["precision"]
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    raise ValueError(f"unsupported precision: {precision}")


def audit_mpk(archive: Path, component: str) -> None:
    """Require the whole component on one MLA segment, with no host code, and its declared float32 interface."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = sorted(manifest.get("plugins", []), key=lambda item: item.get("sequence", 0))
    processors = [str(plugin.get("processor", "")).upper() for plugin in plugins]
    if len(elfs) != 1 or shared_objects or processors.count("MLA") != 1 or {"A65", "APU"} & set(processors):
        raise RuntimeError(
            f"invalid {component} MPK: {len(elfs)} ELF(s), shared objects {shared_objects}, plugins run on {processors}"
        )
    interface = INTERFACES[component]
    inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    expected = {name: int(np.prod(shape)) * 4 for name, shape in interface["inputs"].items()}
    if inputs != expected:
        raise RuntimeError(f"{component} MPK input interface {inputs}, expected {expected}")
    terminal = plugins[-1] if plugins else {}
    kernel = str(terminal.get("config_params", {}).get("kernel", ""))
    outputs = sorted(node.get("size") for node in terminal.get("output_nodes", []))
    if kernel not in OUTPUT_KERNELS or outputs != sorted(
        int(np.prod(shape)) * 4 for shape in interface["outputs"].values()
    ):
        raise RuntimeError(f"{component} MPK output interface mismatch: kernel {kernel!r}, sizes {outputs}")


@dataclass(frozen=True)
class ComponentBuild:
    """What the process that quantizes and compiles one component needs."""

    component: str
    graph: Path
    build_dir: Path
    model_name: str
    parameters: dict[str, Any]


def built_archive(build: ComponentBuild) -> Path:
    """The one MPK in the component's build_dir."""
    archives = sorted(build.build_dir.glob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one {build.component} MPK, found {len(archives)}")
    return archives[0]


def peak_memory_gib() -> float:
    """The most resident memory this process has held, in GiB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports the peak in KiB, macOS in bytes.
    return peak / (2**30 if sys.platform == "darwin" else 2**20)


def build_component(build: ComponentBuild) -> None:
    """Quantize and compile one component into its build_dir, audit its MPK, and log the process's peak memory."""
    # The Model Compiler configures the root logger on import; force this format and level over it.
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    component, parameters = build.component, build.parameters
    importer = onnx_source(
        str(build.graph),
        shape_dict={name: tuple(shape) for name, shape in INTERFACES[component]["inputs"].items()},
        layout="NCHW",
    )
    print(f"Quantizing {component} as {parameters['precision']} without calibration", flush=True)
    try:
        quantized = load_model(importer, target=gen2_target).quantize(
            calibration_data=None,
            quantization_config=quantization(parameters),
            model_name=build.model_name,
            log_level=compiler_log_level(),
        )
    except SystemExit as error:
        raise RuntimeError(f"quantizing {component} failed; the AFE log above names the cause") from error
    build.build_dir.mkdir(parents=True)
    try:
        quantized.compile(output_path=str(build.build_dir), batch_size=1, compress=True, log_level=compiler_log_level())
    except SystemExit as error:
        raise RuntimeError(f"compiling {component} failed; the AFE log above names the cause") from error
    audit_mpk(built_archive(build), component)
    print(f"Peak memory compiling {component}: {peak_memory_gib():.1f} GiB", flush=True)


def run_in_process(target: Callable[..., None], *arguments: Any) -> None:
    """Run target in its own process, so the compiler's memory returns to the system after it.

    A process that raises or is killed, as one out of memory is, exits with a nonzero code, which fails the build.
    """
    process = multiprocessing.get_context("spawn").Process(target=target, args=arguments)
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{target.__name__} failed with exit code {process.exitcode}")


def write_compile_outputs(
    output_dir: Path, profile_id: str, archives: dict[str, Path], graphs: dict[str, Path]
) -> None:
    manifest = {
        "model_id": MODEL_ID,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": [
            {
                "component_id": component,
                "mpk_path": f"{component}/{archives[component].name}",
                "mpk_sha256": sha256_file(archives[component])[0],
            }
            for component in COMPONENTS
        ],
        "derived_graphs": [
            {"component_id": component, "sha256": sha256_file(graphs[component])[0]} for component in COMPONENTS
        ],
    }
    (output_dir / "compile-outputs.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def compile_model(graphs: dict[str, Path], output_dir: Path, profile_id: str) -> dict[str, Path]:
    parameters = _component_parameters(profile_id)
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        archives = {}
        for component in COMPONENTS:
            model_name = f"{MODEL_ID}_{profile_id}_{component}"
            build = ComponentBuild(
                component=component,
                graph=graphs[component],
                build_dir=Path(temporary) / model_name,
                model_name=model_name,
                parameters=parameters[component],
            )
            run_in_process(build_component, build)
            built = built_archive(build)
            archives[component] = output_dir / component / built.name
            archives[component].parent.mkdir(parents=True)
            shutil.copyfile(built, archives[component])
        write_compile_outputs(output_dir, profile_id, archives, graphs)
    return archives


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    # One graph per component, in conversion.outputs order, which is COMPONENTS order.
    graphs = dict(zip(COMPONENTS, arguments.models, strict=True))
    archives = compile_model(graphs, arguments.output_dir, arguments.build_profile)
    for component, archive in archives.items():
        print(f"Compiled {component} MPK: {archive}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
