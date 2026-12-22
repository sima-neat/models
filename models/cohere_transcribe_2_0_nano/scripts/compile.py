"""Compile the Cohere Transcribe 2.0 Nano encoder and quantize the CPU decoder to INT8.

See docs/getting-started.md for setup and commands and docs/local-development.md to assemble a local package.
"""

from __future__ import annotations

import gc
import json
import logging
import os
from pathlib import Path
from typing import Any

from afe.apis.defines import gen2_target
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from model_registry.model import conversion_outputs
from model_utils.compile import compiler_log_level, component_parameters, parse_arguments, temporary_build_dir
from quantize import quantization_config, quantize_cpu_graph
from surgery import COMPONENT_ID, GRAPHS, RUNTIME_CONFIG_FILE
from utils.compile_helpers import audit_mpk, find_encoder_mpk, save_outputs

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = MODEL_DIR.name
DECODER_FILE = "decoder_cpu_int8.onnx"


def compile_model(converted: dict[str, Path], output_dir: Path, profile_id: str) -> Path:
    """Compile the encoder and quantize the decoder from conversion outputs keyed by declared file name."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    runtime_config = json.loads(converted[RUNTIME_CONFIG_FILE].read_text(encoding="utf-8"))
    with temporary_build_dir() as temporary:
        decoder = temporary / DECODER_FILE
        quantize_cpu_graph(converted[GRAPHS["decoder"]], decoder)

        build_dir = temporary / "compiled"
        compile_encoder(converted[GRAPHS[COMPONENT_ID]], build_dir, f"{MODEL_ID}_{profile_id}", parameters)
        built = find_encoder_mpk(build_dir)
        audit_mpk(built, runtime_config)

        return save_outputs(output_dir, built, decoder, converted, MODEL_ID, profile_id)


def compile_encoder(graph: Path, build_dir: Path, name: str, parameters: dict[str, Any]) -> None:
    # Limit simulator memory on the compile runner.
    simulator_threads = os.environ.setdefault("SIMA_MLA_SIM_PARALLEL", "1")
    logging.info("MLA simulator threads: %s", simulator_threads)

    importer = onnx_source(str(graph), layout="NCHW", flexible_batch_size=False)
    loaded = load_model(importer, target=gen2_target)
    quantized = loaded.quantize(
        calibration_data=None,
        quantization_config=quantization_config(parameters),
        model_name=name,
        log_level=compiler_log_level(),
    )

    # Free the imported FP32 model before compiling the quantized model.
    del loaded
    gc.collect()
    quantized.compile(output_path=str(build_dir), batch_size=1, log_level=compiler_log_level(), preserve=False)


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)

    # A resolved path can point to a content-addressed file without its declared name.
    converted = dict(zip(conversion_outputs(MODEL_DIR), arguments.models, strict=True))
    archive = compile_model(converted, arguments.output_dir, arguments.build_profile)
    print(f"Compiled MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
