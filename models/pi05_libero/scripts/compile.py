"""Compile π0.5's vision encoder, LLM and action expert into one MPK each.

See docs/getting-started.md for setup and commands and docs/local-development.md to assemble a local package.
"""

from __future__ import annotations

import gc
import logging
import os
from pathlib import Path
from typing import Any

from afe.apis.defines import gen2_target
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from model_registry.model import conversion_outputs
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    run_in_subprocess,
    temporary_build_dir,
)
from quantize import quantization_config
from surgery import COMPONENTS, INPUTS, OUTPUTS, parts
from utils.compile_helpers import channels_last, restore_fp32_weights, save_outputs
from utils.mpk_utils import merge_mpks

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = MODEL_DIR.name


def compile_model(converted: dict[str, Path], output_dir: Path, profile_id: str) -> Path:
    """Compile every graph on its own and join each component's into one MPK."""
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    with temporary_build_dir() as temporary:
        mpks = {}
        for component in COMPONENTS:
            parameters = component_parameters(MODEL_DIR, profile_id, component)
            compiled = {}
            for name, (_, outputs) in parts(component).items():
                build_dir = temporary / name
                # A process per graph returns the compiler's memory before the next one starts.
                run_in_subprocess(
                    compile_graph,
                    graph=converted[f"{name}.onnx"],
                    # The compiler names the ELF after the model, and one MPK holds several.
                    name=f"{MODEL_ID}_{name}",
                    build_dir=build_dir,
                    parameters=parameters,
                )
                compiled[find_one_mpk(build_dir)] = list(outputs)

            mpks[component] = temporary / f"{MODEL_ID}_{profile_id}_{component}_mpk.tar.gz"
            # Neat loads one MPK per component and runs its ELFs in order. This also audits a component of one graph.
            merge_mpks(compiled, mpks[component], channels_last(INPUTS[component]), channels_last(OUTPUTS[component]))

        return save_outputs(output_dir, mpks, converted, MODEL_ID, profile_id)


def compile_graph(graph: Path, name: str, build_dir: Path, parameters: dict[str, Any]) -> None:
    # Limit simulator memory on the compile runner.
    os.environ.setdefault("SIMA_MLA_SIM_PARALLEL", "1")

    graph = restore_fp32_weights(graph, build_dir.with_suffix(".onnx"))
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
    quantized.compile(output_path=str(build_dir), log_level=compiler_log_level(), preserve=False)


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)

    # A resolved path can point to a content-addressed file without its declared name.
    converted = dict(zip(conversion_outputs(MODEL_DIR), arguments.models, strict=True))
    package = compile_model(converted, arguments.output_dir, arguments.build_profile)
    print(f"Compiled package: {package}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
