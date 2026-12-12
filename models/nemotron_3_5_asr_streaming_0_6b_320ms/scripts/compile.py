#!/usr/bin/env python3
"""Export Nemotron 3.5 ASR Streaming's cached encoder from its checkpoint, compile it with BF16 activations, and
quantize its CPU predictor and joiner to INT8."""

from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from afe.apis.defines import QuantizationParams, SkipCalibration, bfloat16_scheme, gen2_target, quantization_scheme
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from model_registry.compile_script import compiler_log_level, component_parameters, read_mpk_manifest
from model_registry.conversion import conversion_outputs
from model_registry.fetch import sha256_file
from model_registry.model import load_model as load_metadata
from surgery import (
    ENCODER_GRAPH,
    FRONTEND_FILE,
    PROCESSOR_CONFIG_FILE,
    RUNTIME_CONFIG_FILE,
    TOKENIZER_FILE,
    graph_interface,
    prepare_model,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "nemotron_3_5_asr_streaming_0_6b_320ms"
COMPONENT_ID = "model"
# The CPU graphs surgery.py exports, and the INT8 file each ships as.
CPU_GRAPHS = {"predictor": "predictor_cpu_int8.onnx", "joiner": "joiner_cpu_int8.onnx"}
NOTICE_FILE = "NOTICE.txt"
# What the package ships beside the encoder MPK, under <output-dir>/model/.
RUNTIME_FILES = (
    *CPU_GRAPHS.values(),
    TOKENIZER_FILE,
    PROCESSOR_CONFIG_FILE,
    RUNTIME_CONFIG_FILE,
    FRONTEND_FILE,
    NOTICE_FILE,
)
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
# ONNX Runtime threads while it folds a CPU graph's constants.
CPU_QUANTIZATION_THREADS = 2


def _quantization(precision: str) -> QuantizationParams:
    """The compiler's activation and weight formats for a precision. BF16 activations need no calibration."""
    if precision == "w8a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Each token's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=True,
        )
    raise ValueError(f"unsupported precision: {precision}")


def quantize_cpu_graph(source: Path, destination: Path) -> None:
    """Write a CPU graph with INT8 weights that ONNX Runtime scales from each input at run time."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        # Dynamic quantization takes a MatMul weight only as an initializer, so ONNX Runtime first folds the
        # Transpose and Reshape the export left in front of the weights.
        folded = Path(directory) / "folded.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = CPU_QUANTIZATION_THREADS
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = str(folded)
        ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
        quantize_dynamic(
            folded,
            destination,
            per_channel=True,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["Gather", "LSTM", "MatMul"],
        )
    onnx.checker.check_model(str(destination))


def audit_mpk(
    archive: Path, inputs: dict[str, tuple[int, ...]], outputs: dict[str, tuple[int, ...]]
) -> dict[str, list[dict[str, Any]]]:
    """Require one MLA plugin between float32/BF16 casts and the encoder's interface; return its BF16 ports.

    The application feeds the MLA plugin BF16 tensors directly, so each port is returned with the name of the
    encoder tensor it carries, the shape the MPK lays it out in, and its size in bytes.
    """
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = manifest.get("plugins", [])
    mla_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() == "MLA"]
    host_kernels = {plugin["config_params"].get("kernel") for plugin in plugins if plugin not in mla_plugins}
    if len(elfs) != 1 or len(mla_plugins) != 1 or shared_objects or not host_kernels <= HOST_KERNELS:
        raise RuntimeError(
            f"invalid encoder MPK: MLA={len(mla_plugins)}, ELF={len(elfs)}, shared_objects={shared_objects}, "
            f"host stages={sorted(map(str, host_kernels))}, expected only {sorted(HOST_KERNELS)}"
        )
    public_inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    expected_inputs = {name: math.prod(shape) * FLOAT32_BYTES for name, shape in inputs.items()}
    if public_inputs != expected_inputs:
        raise RuntimeError(f"encoder MPK input interface mismatch: {public_inputs}, expected {expected_inputs}")

    casts = [plugin for plugin in plugins if plugin["config_params"].get("kernel") == "cast_transform"]
    cast_to_bf16 = {port["name"]: plugin for plugin in casts for port in plugin["output_nodes"]}
    cast_from_bf16 = {port["name"]: plugin for plugin in casts for port in plugin["input_nodes"]}
    input_ports, output_ports = [], []
    for port in mla_plugins[0]["input_nodes"]:
        cast = cast_to_bf16[port["name"]]
        parameters = cast["config_params"]["params"]
        name = cast["input_nodes"][0]["name"]
        if parameters["out_dtype"] != "bfloat16" or port["size"] != math.prod(inputs[name]) * BF16_BYTES:
            raise RuntimeError(f"encoder MPK input {name} is {parameters['out_dtype']} in {port['size']} bytes")
        input_ports.append({"name": name, "shape": parameters["output_shapes"][0], "bytes": port["size"]})
    # The MLA plugin returns its outputs in the encoder graph's order.
    for (name, shape), port in zip(outputs.items(), mla_plugins[0]["output_nodes"], strict=True):
        parameters = cast_from_bf16[port["name"]]["config_params"]["params"]
        if parameters["in_dtype"] != "bfloat16" or port["size"] != math.prod(shape) * BF16_BYTES:
            raise RuntimeError(f"encoder MPK output {name} is {parameters['in_dtype']} in {port['size']} bytes")
        output_ports.append({"name": name, "shape": parameters["input_shapes"][0], "bytes": port["size"]})
    return {"inputs": input_ports, "outputs": output_ports}


def _export_phase(source: Path, graphs_dir: Path, parameters: dict[str, Any]) -> None:
    """Export the checkpoint's graphs and runtime files into graphs_dir, and quantize the CPU graphs to INT8."""
    paths = prepare_model(source, graphs_dir, parameters)
    for name, filename in CPU_GRAPHS.items():
        quantize_cpu_graph(paths[name], graphs_dir / filename)


def _compile_phase(graph: Path, build_dir: Path, model_name: str, precision: str) -> None:
    """Quantize the encoder graph and compile it into build_dir."""
    loaded = load_model(onnx_source(str(graph), layout="NCHW", flexible_batch_size=False), target=gen2_target)
    quantized = loaded.quantize(
        calibration_data=None,
        quantization_config=_quantization(precision),
        model_name=model_name,
        log_level=compiler_log_level(),
    )
    # Compilation reads only the quantized model, so the float32 import is freed first.
    del loaded
    quantized.compile(output_path=str(build_dir), batch_size=1, log_level=compiler_log_level(), preserve=False)


def _execute_phase(target: Callable[..., None], arguments: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    try:
        target(**arguments)
    except SystemExit as error:
        # AFE reports a failed quantization or compilation by raising SystemExit(), which exits with code 0.
        raise RuntimeError(f"{target.__name__} stopped in AFE; the AFE log above names the cause") from error


def _run_phase(name: str, target: Callable[..., None], **arguments: Any) -> None:
    """Run one phase in its own process, so the export's memory is released before the compiler starts."""
    logging.info("Starting %s", name)
    process = multiprocessing.get_context("spawn").Process(name=name, target=_execute_phase, args=(target, arguments))
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{name} failed with exit code {process.exitcode}")
    logging.info("Completed %s", name)


def _find_mpk(build_dir: Path) -> Path:
    archives = sorted(build_dir.rglob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one encoder MPK, found {len(archives)}")
    return archives[0]


def _notice() -> str:
    metadata = load_metadata(MODEL_DIR)
    return NOTICE.format(
        display_name=metadata["display_name"],
        repository=metadata["upstream"]["repository"],
        revision=metadata["upstream"]["revision"],
        spdx=metadata["license"]["spdx"],
    )


def write_compile_outputs(output_dir: Path, archive: Path, profile_id: str) -> None:
    """Write compile-outputs.json, which records the encoder MPK and each runtime file beside it."""
    manifest = {
        "model_id": MODEL_ID,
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
            {"path": f"{COMPONENT_ID}/{name}", "sha256": sha256_file(archive.parent / name)[0]}
            for name in RUNTIME_FILES
        ],
    }
    (output_dir / "compile-outputs.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def compile_model(source: Path, profile_id: str, output_dir: Path) -> Path:
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        graphs_dir, build_dir = Path(temporary) / "graphs", Path(temporary) / "compiled"
        _run_phase("Nemotron graph export", _export_phase, source=source, graphs_dir=graphs_dir, parameters=parameters)
        _run_phase(
            "Nemotron encoder compilation",
            _compile_phase,
            graph=graphs_dir / ENCODER_GRAPH,
            build_dir=build_dir,
            model_name=f"{MODEL_ID}_{profile_id}",
            precision=str(parameters["precision"]),
        )
        built = _find_mpk(build_dir)
        ports = audit_mpk(built, *graph_interface(graphs_dir / ENCODER_GRAPH))

        component_dir = output_dir / COMPONENT_ID
        component_dir.mkdir(parents=True)
        archive = component_dir / built.name
        shutil.copyfile(built, archive)
        for name in (*CPU_GRAPHS.values(), TOKENIZER_FILE, PROCESSOR_CONFIG_FILE, FRONTEND_FILE):
            shutil.copyfile(graphs_dir / name, component_dir / name)
        config = json.loads((graphs_dir / RUNTIME_CONFIG_FILE).read_text(encoding="utf-8"))
    (component_dir / RUNTIME_CONFIG_FILE).write_text(json.dumps({**config, **ports}, indent=2) + "\n", encoding="utf-8")
    (component_dir / NOTICE_FILE).write_text(_notice(), encoding="utf-8")
    write_compile_outputs(output_dir, archive, profile_id)
    return archive


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="the verified checkpoint bundle from convert.py")
    parser.add_argument("--output-dir", type=Path, required=True, help="the build's output directory")
    parser.add_argument("--build-profile", required=True)
    parser.add_argument("--compile-invocation", required=True, help="the profile's one invocation, named after it")
    args = parser.parse_args()
    if args.compile_invocation != args.build_profile:
        parser.error("a build profile compiles in one invocation named after it")
    (bundle,) = conversion_outputs(MODEL_DIR)
    # Check the suffix before resolving, so a symbolic link named like the bundle to a file without one passes.
    if args.model.suffix != Path(bundle).suffix:
        parser.error(f"--model must be the verified {bundle} from the conversion, not {args.model}")
    source = args.model.expanduser().resolve()
    if not source.is_file():
        parser.error(f"model does not exist: {source}")
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)

    archive = compile_model(source, args.build_profile, args.output_dir.expanduser().resolve())

    logging.info("Compiled %s MPK: %s", COMPONENT_ID, archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
