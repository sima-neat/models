"""Compile GR00T N1.6's vision encoder, LLM and action expert into one MPK each.

See docs/getting-started.md for setup and commands and docs/local-development.md to assemble a local package.
"""

from __future__ import annotations

import gc
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from surgery import COMPONENTS, INPUTS, OUTPUTS, PARTS, graph_name, part_interface
from utils.compile_helpers import channels_last, save_outputs
from utils.mpk_utils import merge_mpks

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = MODEL_DIR.name
# A part takes one CPU and up to 9 GB, the action expert 28 GB. Lower this on a machine with less than 100 GB.
PARALLEL_PARTS = 12


def compile_model(converted: dict[str, Path], output_dir: Path, profile_id: str) -> None:
    """Compile every part on its own and join each component's parts into one MPK."""
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    with temporary_build_dir() as temporary:
        # Each component's build directories in run order, with the names of the outputs its parts return.
        builds: dict[str, dict[Path, list[str]]] = {component: {} for component in COMPONENTS}
        with ThreadPoolExecutor(PARALLEL_PARTS) as pool:
            jobs = {}
            for component in COMPONENTS:
                parameters = component_parameters(MODEL_DIR, profile_id, component)
                for layers in PARTS[component]:
                    graph = graph_name(component, layers)
                    # The compiler names the ELF after the model, and one MPK holds several.
                    name = f"{MODEL_ID}_{profile_id}_{Path(graph).stem}"
                    build_dir = temporary / name
                    builds[component][build_dir] = list(part_interface(component, layers)[1])
                    job = pool.submit(
                        # A process per part returns the compiler's memory when it ends.
                        run_in_subprocess,
                        compile_part,
                        graph=converted[graph],
                        name=name,
                        build_dir=build_dir,
                        parameters=parameters,
                    )
                    jobs[job] = name
            for job in as_completed(jobs):
                if error := job.exception():
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise RuntimeError(f"Model Compiler failed on {jobs[job]}") from error

        mpks = {}
        for component, build_dirs in builds.items():
            compiled = {find_one_mpk(build_dir): outputs for build_dir, outputs in build_dirs.items()}
            mpks[component] = temporary / f"{MODEL_ID}_{profile_id}_{component}_mpk.tar.gz"
            # Neat loads one MPK per component and runs its ELFs in order.
            merge_mpks(compiled, mpks[component], channels_last(INPUTS[component]), channels_last(OUTPUTS[component]))

        save_outputs(output_dir, mpks, converted, MODEL_ID, profile_id)


def compile_part(graph: Path, name: str, build_dir: Path, parameters: dict[str, Any]) -> None:
    # Limit simulator memory on the compile runner.
    os.environ.setdefault("SIMA_MLA_SIM_PARALLEL", "1")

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
    quantized.compile(output_path=str(build_dir), log_level=compiler_log_level())


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)

    # A resolved path can point to a content-addressed file without its declared name.
    converted = dict(zip(conversion_outputs(MODEL_DIR), arguments.models, strict=True))
    compile_model(converted, arguments.output_dir, arguments.build_profile)
    print(f"Compiled package: {arguments.output_dir}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
