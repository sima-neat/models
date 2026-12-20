r"""Compile Fluid Speech Pro's converted clean mode encoder with BF16 activations and INT8 weights, and quantize its
converted predictor and joiner to INT8 for the CPU.

It takes one --model per conversion output: the encoder, predictor and joiner graphs, and the files the application
reads, which the package ships unchanged. Run it from the repository root in a Model Compiler environment with this
checkout's tools installed (step 5 of docs/getting-started.md), on the outputs the conversion wrote (step 4). The w8a16
build reads no calibration data.

    python models/fluid_speech_pro_clean/scripts/compile.py \
        --model build/fluid_speech_pro_clean/onnx/model.onnx \
        --model build/fluid_speech_pro_clean/onnx/predictor.onnx \
        --model build/fluid_speech_pro_clean/onnx/joiner.onnx \
        --model build/fluid_speech_pro_clean/onnx/tokenizer.json \
        --model build/fluid_speech_pro_clean/onnx/processor_config.json \
        --model build/fluid_speech_pro_clean/onnx/frontend.npz \
        --model build/fluid_speech_pro_clean/onnx/runtime_config.json \
        --build-profile w8a16 \
        --output-dir build/fluid_speech_pro_clean/w8a16

It writes compile-outputs.json under build/fluid_speech_pro_clean/w8a16, and in its model folder:

    fluid_speech_pro_clean_w8a16_mpk.tar.gz
    predictor_cpu_int8.onnx
    joiner_cpu_int8.onnx
    tokenizer.json, processor_config.json, frontend.npz, runtime_config.json
    NOTICE.txt

Prepare a local build for inference in docs/local-development.md lays these files out as the package inference.py reads,
and the benchmarks take the MPK as --mpk.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from afe.apis.defines import gen2_target
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from model_registry.fetch import sha256_file
from model_registry.model import conversion_outputs
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    parse_arguments,
    read_mpk_manifest,
    temporary_build_dir,
)
from quantize import quantization_config, quantize_cpu_graph
from surgery import COMPONENT_ID, GRAPHS, INPUTS, WINDOW, Window
from surgery import RUNTIME_FILES as SURGERY_RUNTIME_FILES

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "fluid_speech_pro_clean"
# The converted CPU graphs, and the INT8 file each ships as.
CPU_GRAPHS = {GRAPHS["predictor"]: "predictor_cpu_int8.onnx", GRAPHS["joiner"]: "joiner_cpu_int8.onnx"}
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


def compile_model(converted: dict[str, Path], output_dir: Path, profile_id: str) -> Path:
    """Compile the encoder and quantize the CPU graphs, from the conversion outputs keyed by file name."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    quantization = quantization_config(parameters)
    name = f"{MODEL_ID}_{profile_id}"
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    # One MLA simulator thread, unless the environment sets another count, bounds the simulator's memory.
    simulator_threads = os.environ.setdefault("SIMA_MLA_SIM_PARALLEL", "1")
    logging.info("MLA simulator threads: %s", simulator_threads)

    with temporary_build_dir() as temporary:
        cpu_graphs_dir = temporary / "cpu_graphs"
        # ONNX Runtime runs the predictor and joiner with INT8 weights; the Model Compiler never sees them.
        cpu_graphs_dir.mkdir()
        for graph, int8_graph in CPU_GRAPHS.items():
            quantize_cpu_graph(converted[graph], cpu_graphs_dir / int8_graph)
        built = _compile_encoder(converted[GRAPHS[COMPONENT_ID]], temporary / "compiled", name, quantization)
        audit_mpk(built, WINDOW)

        # output_dir is created only now, once every step that can fail on the model has passed.
        component_dir = output_dir / COMPONENT_ID
        component_dir.mkdir(parents=True)
        archive = component_dir / built.name
        shutil.copyfile(built, archive)
        for int8_graph in CPU_GRAPHS.values():
            shutil.copyfile(cpu_graphs_dir / int8_graph, component_dir / int8_graph)
    ship_application_files(converted, component_dir)
    write_notice(component_dir)
    write_compile_outputs(output_dir, archive, profile_id)
    return archive


def _compile_encoder(graph: Path, build_dir: Path, name: str, quantization: QuantizationParams) -> Path:
    """Load, quantize and compile the encoder graph into build_dir, and return the one MPK it wrote."""
    try:
        importer = onnx_source(str(graph), layout="NCHW", flexible_batch_size=False)
        loaded = load_model(importer, target=gen2_target)
        quantized = loaded.quantize(
            calibration_data=None, quantization_config=quantization, model_name=name, log_level=compiler_log_level()
        )
        # The compile reads only the quantized model, so the imported FP32 model is freed before it starts.
        del loaded
        gc.collect()
        quantized.compile(output_path=str(build_dir), log_level=compiler_log_level(), preserve=False)
    except SystemExit as error:
        # AFE reports a failed quantization or compilation by raising SystemExit(), which exits with code 0.
        raise RuntimeError("the encoder build stopped in AFE; the AFE log above names the cause") from error
    archives = sorted(build_dir.rglob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one encoder MPK, found {len(archives)}")
    return archives[0]


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR, argv)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)

    # Keyed by declared name: a resolved path may be a content-addressed file without it.
    converted = dict(zip(conversion_outputs(MODEL_DIR), arguments.models, strict=True))
    archive = compile_model(converted, arguments.output_dir, arguments.build_profile)
    print(f"Compiled MPK: {archive}", flush=True)
    return 0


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


def ship_application_files(converted: dict[str, Path], component_dir: Path) -> None:
    """Ship the converted files the application reads beside the encoder MPK, unchanged."""
    for name in SURGERY_RUNTIME_FILES:
        shutil.copyfile(converted[name], component_dir / name)


if __name__ == "__main__":
    raise SystemExit(main())
