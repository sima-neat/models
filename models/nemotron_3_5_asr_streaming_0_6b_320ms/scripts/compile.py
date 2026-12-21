#!/usr/bin/env python3
r"""Compile Nemotron 3.5 ASR Streaming's converted cached encoder with BF16 activations, and quantize its converted CPU
predictor and joiner to INT8.

It takes one --model per conversion output: the encoder, predictor and joiner graphs, and the files the application
reads. The package ships them unchanged, except runtime_config.json, which gains the encoder MPK's ports. Run it from
the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the outputs the conversion wrote (step 4). The w8a16 build reads no calibration data.

    python models/nemotron_3_5_asr_streaming_0_6b_320ms/scripts/compile.py \
        --model build/nemotron_3_5_asr_streaming_0_6b_320ms/onnx/model.onnx \
        --model build/nemotron_3_5_asr_streaming_0_6b_320ms/onnx/predictor.onnx \
        --model build/nemotron_3_5_asr_streaming_0_6b_320ms/onnx/joiner.onnx \
        --model build/nemotron_3_5_asr_streaming_0_6b_320ms/onnx/tokenizer.json \
        --model build/nemotron_3_5_asr_streaming_0_6b_320ms/onnx/processor_config.json \
        --model build/nemotron_3_5_asr_streaming_0_6b_320ms/onnx/frontend.npz \
        --model build/nemotron_3_5_asr_streaming_0_6b_320ms/onnx/runtime_config.json \
        --build-profile w8a16 \
        --output-dir build/nemotron_3_5_asr_streaming_0_6b_320ms/w8a16

It writes compile-outputs.json under build/nemotron_3_5_asr_streaming_0_6b_320ms/w8a16, and in its model folder:

    nemotron_3_5_asr_streaming_0_6b_320ms_w8a16_mpk.tar.gz
    predictor_cpu_int8.onnx
    joiner_cpu_int8.onnx
    tokenizer.json, processor_config.json, frontend.npz, runtime_config.json
    NOTICE.txt

Prepare a local build for inference in docs/local-development.md lays these files out as the package inference.py reads,
and the benchmarks take the MPK as --mpk.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from afe.apis.defines import gen2_target
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from model_registry.model import conversion_outputs
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    parse_arguments,
    temporary_build_dir,
)
from quantize import quantization_config, quantize_cpu_graph
from surgery import (
    ENCODER_GRAPH,
    FRONTEND_FILE,
    JOINER_GRAPH,
    PREDICTOR_GRAPH,
    PROCESSOR_CONFIG_FILE,
    RUNTIME_CONFIG_FILE,
    TOKENIZER_FILE,
)
from utils.compile_helpers import NOTICE_FILE, audit_mpk, find_encoder_mpk, run_in_subprocess, save_outputs
from utils.surgery_helpers import graph_interface

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "nemotron_3_5_asr_streaming_0_6b_320ms"
COMPONENT_ID = "model"
# The converted CPU graphs, and the INT8 file each ships as.
CPU_GRAPHS = {PREDICTOR_GRAPH: "predictor_cpu_int8.onnx", JOINER_GRAPH: "joiner_cpu_int8.onnx"}
# What the package ships beside the encoder MPK, under <output-dir>/model/.
RUNTIME_FILES = (
    *CPU_GRAPHS.values(),
    TOKENIZER_FILE,
    PROCESSOR_CONFIG_FILE,
    RUNTIME_CONFIG_FILE,
    FRONTEND_FILE,
    NOTICE_FILE,
)


def compile_model(converted: dict[str, Path], profile_id: str, output_dir: Path) -> Path:
    """Compile the encoder and quantize the CPU graphs, from the conversion outputs keyed by file name."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    encoder_graph = converted[ENCODER_GRAPH]
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    with temporary_build_dir() as temporary:
        cpu_graphs_dir, build_dir = temporary / "cpu_graphs", temporary / "compiled"
        # ONNX Runtime runs the predictor and joiner with INT8 weights, so the Model Compiler never sees them.
        cpu_graphs_dir.mkdir()
        for graph, int8_graph in CPU_GRAPHS.items():
            quantize_cpu_graph(converted[graph], cpu_graphs_dir / int8_graph)

        run_in_subprocess(
            compile_encoder,
            graph=encoder_graph,
            build_dir=build_dir,
            model_name=f"{MODEL_ID}_{profile_id}",
            parameters=parameters,
        )

        built = find_encoder_mpk(build_dir)
        ports = audit_mpk(built, *graph_interface(encoder_graph))

        # The output directory is created only now, once every step that can fail on the model has passed.
        return save_outputs(
            output_dir / COMPONENT_ID,
            built,
            ports,
            cpu_graphs=[cpu_graphs_dir / int8_graph for int8_graph in CPU_GRAPHS.values()],
            converted=converted,
            runtime_files=RUNTIME_FILES,
            metadata=load_metadata(MODEL_DIR),
            profile_id=profile_id,
        )


def compile_encoder(graph: Path, build_dir: Path, model_name: str, parameters: dict[str, Any]) -> None:
    """Load, quantize and compile the encoder graph into build_dir. compile_model runs it in its own process."""
    importer = onnx_source(str(graph), layout="NCHW", flexible_batch_size=False)
    loaded = load_model(importer, target=gen2_target)
    quantized = loaded.quantize(
        calibration_data=None,
        quantization_config=quantization_config(parameters),
        model_name=model_name,
        log_level=compiler_log_level(),
    )

    # Compilation reads only the quantized model, so the float32 import is freed first.
    del loaded
    quantized.compile(output_path=str(build_dir), log_level=compiler_log_level(), preserve=False)


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)

    # Keyed by declared name: a resolved path may be a content-addressed file without it.
    converted = dict(zip(conversion_outputs(MODEL_DIR), arguments.models, strict=True))
    archive = compile_model(converted, arguments.build_profile, arguments.output_dir)

    print(f"Compiled {COMPONENT_ID} MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
