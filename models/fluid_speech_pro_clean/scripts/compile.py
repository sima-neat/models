"""Export Fluid Speech Pro in clean mode in PyTorch, compile its encoder with BF16 activations and INT8 weights,
and quantize its predictor and joiner to INT8 for the CPU."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import multiprocessing
import os
import shutil
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from afe.apis.defines import QuantizationParams, SkipCalibration, bfloat16_scheme, gen2_target, quantization_scheme
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from model_registry.compile_script import compiler_log_level, component_parameters, read_mpk_manifest
from model_registry.conversion import conversion_outputs
from model_registry.fetch import sha256_file
from model_registry.model import load_model as load_metadata
from surgery import COMPONENT_ID, GRAPHS, INPUTS, Window, prepare_model
from surgery import RUNTIME_FILES as SURGERY_RUNTIME_FILES

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "fluid_speech_pro_clean"
# The INT8 graphs the CPU runs, by the surgery graph each is quantized from.
CPU_GRAPHS = {"predictor": "predictor_cpu_int8.onnx", "joiner": "joiner_cpu_int8.onnx"}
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
RUNTIME_FILES = (*CPU_GRAPHS.values(), *SURGERY_RUNTIME_FILES, NOTICE_FILE)
# The stages the compiler adds around the MLA segment of a BF16 build: one cast from FP32 to BF16 for each
# input, one cast back for the output, and a pass-through that publishes an output.
HOST_KERNELS = {"cast_transform", "pass_through"}


def _quantization(precision: str) -> QuantizationParams:
    """The compiler's activation and weight formats. BF16 activations need no measured ranges, so the build
    takes no calibration data."""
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
    """Quantize one CPU graph's weights to INT8, with activations quantized as it runs."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        # Dynamic quantization needs each MatMul weight as an initializer. ONNX Runtime's basic optimizations
        # fold the Transpose and Reshape the export leaves in front of them.
        folded = Path(directory) / "folded.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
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


def _export_phase(source: Path, graphs_dir: Path, runtime_dir: Path, window: Window) -> None:
    """Export the graphs, quantize the two the CPU runs, and put the runtime files beside them."""
    graphs = prepare_model(source, graphs_dir, window)
    for name, filename in CPU_GRAPHS.items():
        quantize_cpu_graph(graphs[name], runtime_dir / filename)
    for filename in SURGERY_RUNTIME_FILES:
        shutil.copyfile(graphs_dir / filename, runtime_dir / filename)


def _execute_phase(target: Callable[..., None], arguments: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    target(**arguments)


def _run_phase(name: str, target: Callable[..., None], **arguments: Any) -> None:
    """Run one phase in its own process, so its memory is free again when the next phase starts."""
    logging.info("Starting %s", name)
    process = multiprocessing.get_context("spawn").Process(name=name, target=_execute_phase, args=(target, arguments))
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{name} failed with exit code {process.exitcode}")
    logging.info("Completed %s", name)


def _compile_encoder(graph: Path, build_dir: Path, name: str, quantization: QuantizationParams) -> Path:
    try:
        loaded = load_model(onnx_source(str(graph), layout="NCHW", flexible_batch_size=False), target=gen2_target)
        quantized = loaded.quantize(
            calibration_data=None, quantization_config=quantization, model_name=name, log_level=compiler_log_level()
        )
        # The compile reads only the quantized model, so the imported FP32 model is freed before it starts.
        del loaded
        gc.collect()
        quantized.compile(output_path=str(build_dir), batch_size=1, log_level=compiler_log_level(), preserve=False)
    except SystemExit as error:
        # AFE reports a failed quantization or compilation by raising SystemExit(), which exits with code 0.
        raise RuntimeError("the encoder build stopped in AFE; the AFE log above names the cause") from error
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
    if len(elfs) != 1 or processors.count("MLA") != 1 or shared_objects or {"A65", "APU"} & set(processors):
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


def write_notice(directory: Path) -> None:
    metadata = load_metadata(MODEL_DIR)
    notice = NOTICE.format(**metadata["upstream"], attribution=metadata["license"]["attribution"])
    (directory / NOTICE_FILE).write_text(notice, encoding="utf-8")


def write_compile_outputs(output_dir: Path, archive: Path, profile_id: str) -> None:
    """Write compile-outputs.json, which records the MPK and each runtime file the package ships beside it."""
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
            {"path": f"{COMPONENT_ID}/{filename}", "sha256": sha256_file(archive.parent / filename)[0]}
            for filename in RUNTIME_FILES
        ],
    }
    (output_dir / "compile-outputs.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def compile_model(source: Path, output_dir: Path, profile_id: str) -> Path:
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    window = Window.from_parameters(parameters)
    quantization = _quantization(str(parameters["precision"]))
    name = f"{MODEL_ID}_{profile_id}"
    # One MLA simulator thread, unless the environment sets another count, bounds the simulator's memory.
    simulator_threads = os.environ.setdefault("SIMA_MLA_SIM_PARALLEL", "1")
    logging.info("MLA simulator threads: %s", simulator_threads)

    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        graphs_dir = Path(temporary) / "graphs"
        # The export holds the checkpoint in PyTorch and ONNX Runtime at once. Its own process returns that
        # memory before the compiler starts.
        _run_phase(
            "graph export and CPU quantization",
            _export_phase,
            source=source,
            graphs_dir=graphs_dir,
            runtime_dir=component_dir,
            window=window,
        )
        built = _compile_encoder(graphs_dir / GRAPHS[COMPONENT_ID], Path(temporary) / "compiled", name, quantization)
        audit_mpk(built, window)
        archive = component_dir / built.name
        shutil.copyfile(built, archive)
    write_notice(component_dir)
    write_compile_outputs(output_dir, archive, profile_id)
    return archive


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the ONNX recipe command line for a checkpoint source, with each path resolved."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="the verified checkpoint bundle from convert.py")
    parser.add_argument("--output-dir", type=Path, required=True, help="the build's output directory")
    parser.add_argument("--build-profile", required=True)
    parser.add_argument("--compile-invocation", required=True, help="the profile's one invocation, named after it")
    args = parser.parse_args(argv)
    if args.compile_invocation != args.build_profile:
        parser.error("a build profile compiles in one invocation named after it")
    (checkpoint,) = conversion_outputs(MODEL_DIR)
    # Check the suffix before resolving, so a symbolic link to a file without one passes.
    if args.model.suffix != Path(checkpoint).suffix:
        parser.error(f"--model must be the verified {checkpoint} from the conversion workflow, not {args.model}")
    args.model = args.model.expanduser().resolve()
    if not args.model.is_file():
        parser.error(f"model does not exist: {args.model}")
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    archive = compile_model(args.model, args.output_dir, args.build_profile)
    logging.info("Compiled MPK: %s", archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
