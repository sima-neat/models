r"""Compile Fluid Speech Pro's converted verbatim mode encoder with BF16 activations and INT8 weights, and quantize its
converted predictor and joiner to INT8 for the CPU.

It takes one --model per conversion output: the encoder, predictor and joiner graphs, and the files the application
reads, which the package ships unchanged. Run it from the repository root in a Model Compiler environment with this
checkout's tools installed (step 5 of docs/getting-started.md), on the outputs the conversion wrote (step 4). The w8a16
build reads no calibration data.

    python models/fluid_speech_pro_verbatim/scripts/compile.py \
        --model build/fluid_speech_pro_verbatim/onnx/model.onnx \
        --model build/fluid_speech_pro_verbatim/onnx/predictor.onnx \
        --model build/fluid_speech_pro_verbatim/onnx/joiner.onnx \
        --model build/fluid_speech_pro_verbatim/onnx/tokenizer.json \
        --model build/fluid_speech_pro_verbatim/onnx/processor_config.json \
        --model build/fluid_speech_pro_verbatim/onnx/frontend.npz \
        --model build/fluid_speech_pro_verbatim/onnx/runtime_config.json \
        --build-profile w8a16 \
        --output-dir build/fluid_speech_pro_verbatim/w8a16

It writes compile-outputs.json under build/fluid_speech_pro_verbatim/w8a16, and in its model folder:

    fluid_speech_pro_verbatim_w8a16_mpk.tar.gz
    predictor_cpu_int8.onnx
    joiner_cpu_int8.onnx
    tokenizer.json, processor_config.json, frontend.npz, runtime_config.json
    NOTICE.txt

Prepare a local build for inference in docs/local-development.md lays these files out as the package inference.py reads,
and the benchmarks take the MPK as --mpk.
"""

from __future__ import annotations

import gc
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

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
from surgery import COMPONENT_ID, GRAPHS, WINDOW
from surgery import RUNTIME_FILES as SURGERY_RUNTIME_FILES
from utils.compile_helpers import NOTICE_FILE, audit_mpk, find_encoder_mpk, save_outputs

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "fluid_speech_pro_verbatim"
# The converted CPU graphs, and the INT8 file each ships as.
CPU_GRAPHS = {GRAPHS["predictor"]: "predictor_cpu_int8.onnx", GRAPHS["joiner"]: "joiner_cpu_int8.onnx"}
# What the package ships beside the encoder MPK, under <output-dir>/model/.
RUNTIME_FILES = (*CPU_GRAPHS.values(), *SURGERY_RUNTIME_FILES, NOTICE_FILE)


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
        # ONNX Runtime runs the predictor and joiner with INT8 weights, so the Model Compiler never sees them.
        cpu_graphs_dir.mkdir()
        for graph, int8_graph in CPU_GRAPHS.items():
            quantize_cpu_graph(converted[graph], cpu_graphs_dir / int8_graph)

        built = compile_encoder(converted[GRAPHS[COMPONENT_ID]], temporary / "compiled", name, quantization)
        audit_mpk(built, WINDOW)

        # The output directory is created only now, once every step that can fail on the model has passed.
        return save_outputs(
            output_dir / COMPONENT_ID,
            built,
            cpu_graphs=[cpu_graphs_dir / int8_graph for int8_graph in CPU_GRAPHS.values()],
            converted=converted,
            runtime_files=RUNTIME_FILES,
            metadata=load_metadata(MODEL_DIR),
            profile_id=profile_id,
        )


def compile_encoder(graph: Path, build_dir: Path, name: str, quantization: QuantizationParams) -> Path:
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

    return find_encoder_mpk(build_dir)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR, argv)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)

    # Keyed by declared name: a resolved path may be a content-addressed file without it.
    converted = dict(zip(conversion_outputs(MODEL_DIR), arguments.models, strict=True))
    archive = compile_model(converted, arguments.output_dir, arguments.build_profile)
    print(f"Compiled MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
