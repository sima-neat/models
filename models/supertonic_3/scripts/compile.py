#!/usr/bin/env python3
r"""Quantize, verify, and compile Supertonic 3's converted vector estimator and vocoder.

It takes one --model per conversion output: the vector estimator and vocoder graphs, and the runtime tables the package
ships beside their MPKs. Run it from the repository root in a Model Compiler environment with this checkout's tools
installed (step 5 of docs/getting-started.md), on the outputs the conversion wrote (step 4). Neither component reads
calibration data.

    python models/supertonic_3/scripts/compile.py \
        --model build/supertonic_3/onnx/vector_estimator.onnx \
        --model build/supertonic_3/onnx/vocoder.onnx \
        --model build/supertonic_3/onnx/supertonic_runtime_data.npz \
        --build-profile w8a16_w16a16 \
        --output-dir build/supertonic_3/w8a16_w16a16

Each component compiles in its own process, after its quantized graph runs on one seeded synthetic input beside the
float graph. The run writes, under build/supertonic_3/w8a16_w16a16:

    vector_estimator/supertonic_3_w8a16_w16a16_vector_estimator_mpk.tar.gz
    vocoder/supertonic_3_w8a16_w16a16_vocoder_mpk.tar.gz
    supertonic_runtime_data.npz
    compile-outputs.json
    compile-report.json, which records that comparison and each MPK's audit

Prepare a local build for inference in docs/local-development.md lays these files out as the package inference.py reads,
and the benchmarks take each MPK as an --mpk. That guide also fetches the CPU models and voices that model.yaml lists
under resources.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from model_registry.dependencies import resolve_model_compiler
from model_registry.fetch import sha256_file
from model_registry.model import conversion_outputs, mpk_filename
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from quantize import quantization_config
from utils.compile_helpers import (
    COMPILE_REPORT,
    COMPONENTS,
    audit_mpk,
    estimator_sample,
    output_errors,
    reference_outputs,
    run_in_subprocess,
    save_outputs,
    to_nchw,
    to_nhwc,
    write_json,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "supertonic_3"
COMPILER_VERSION = resolve_model_compiler(MODEL_DIR.parents[1])["version"]
COMPONENT_IDS = ("vector_estimator", "vocoder")
# One seeded synthetic sample compares the quantized graph with the float graph.
VERIFICATION_SEED = 1101


def compile_model(
    estimator_graph: Path, vocoder_graph: Path, runtime_data: Path, profile_id: str, output_dir: Path
) -> dict[str, Path]:
    """Compile each component in its own process, then package both MPKs with the runtime tables."""
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    parameters = {
        component_id: component_parameters(MODEL_DIR, profile_id, component_id) for component_id in COMPONENT_IDS
    }
    graphs = {"vector_estimator": estimator_graph, "vocoder": vocoder_graph}

    with temporary_build_dir() as temporary_dir:
        for component_id in COMPONENT_IDS:
            run_in_subprocess(
                compile_component,
                component_id,
                graph=graphs[component_id],
                runtime_data=runtime_data,
                work_dir=temporary_dir / component_id,
                profile_id=profile_id,
                parameters=parameters[component_id],
            )

        return save_outputs(
            temporary_dir,
            output_dir,
            graphs,
            runtime_data,
            converted_names=conversion_outputs(MODEL_DIR),
            model_id=MODEL_ID,
            profile_id=profile_id,
            compiler_version=COMPILER_VERSION,
        )


def compile_component(
    component_id: str,
    graph: Path,
    runtime_data: Path,
    work_dir: Path,
    profile_id: str,
    parameters: dict[str, Any],
) -> None:
    """Quantize, verify and compile one converted graph into work_dir. compile_model runs it in its own process."""
    model_name = mpk_filename(load_metadata(MODEL_DIR), profile_id, component_id).removesuffix("_mpk.tar.gz")
    batch_size = _batch_size(parameters)
    inputs = verification_inputs(component_id, runtime_data)

    quantized = quantize_component(graph, component_id, model_name, parameters)
    verification = verify_quantized(graph, component_id, quantized, inputs)

    build_dir = work_dir / "compiled"
    build_dir.mkdir(parents=True)
    quantized.compile(
        output_path=str(build_dir),
        batch_size=batch_size,
        log_level=compiler_log_level(),
        layer_norm_use_fp32_intermediates=True,
    )
    archive = find_one_mpk(build_dir)

    report = {
        "derived_graph_sha256": sha256_file(graph)[0],
        "mpk": archive.name,
        "batch_size": batch_size,
        "quantized_verification": verification,
        "mpk_audit": audit_mpk(archive, component_id, batch_size),
    }
    write_json(work_dir / COMPILE_REPORT, report)


def _batch_size(parameters: dict[str, Any]) -> int:
    """Input sets one call takes, stacked on a leading axis."""
    batch_size = int(parameters.get("batch_size", 1))
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, found {batch_size}")

    return batch_size


def verification_inputs(component_id: str, runtime_data: Path) -> dict[str, np.ndarray]:
    """The seeded NCHW sample on which the quantized component must agree with its float graph."""
    shapes = COMPONENTS[component_id]["inputs"]
    if component_id == "vocoder":
        rng = np.random.default_rng(VERIFICATION_SEED)
        return {"latent": rng.standard_normal(shapes["latent"], dtype=np.float32)}

    return estimator_sample(shapes, runtime_data, VERIFICATION_SEED)


def quantize_component(graph: Path, component_id: str, model_name: str, parameters: dict[str, Any]) -> Any:
    from afe.apis.defines import gen2_target
    from afe.apis.loaded_net import load_model
    from afe.load.importers.general_importer import onnx_source

    importer = onnx_source(str(graph), shape_dict=COMPONENTS[component_id]["inputs"], layout="NCHW")
    loaded = load_model(importer, target=gen2_target)

    return loaded.quantize(
        calibration_data=None,
        quantization_config=quantization_config(parameters),
        model_name=model_name,
        log_level=compiler_log_level(),
    )


def verify_quantized(
    graph: Path, component_id: str, quantized: Any, inputs: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    """Compare the quantized component with its float graph on the verification sample.

    ONNX Runtime runs the float graph, because the compiler's own float execution of this graph fails.
    """
    from afe.apis.defines import InputName

    reference = reference_outputs(graph, inputs)
    afe_inputs = {InputName(name): to_nhwc(value) for name, value in inputs.items()}
    candidate = list(quantized.execute(inputs=afe_inputs, use_jax=True))
    if len(reference) != len(candidate):
        raise RuntimeError(f"output count mismatch: {len(reference)} != {len(candidate)}")

    shapes = COMPONENTS[component_id]["outputs"].values()

    return [
        output_errors(expected, to_nchw(actual, shape))
        for expected, actual, shape in zip(reference, candidate, shapes, strict=True)
    ]


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    estimator_graph, vocoder_graph, runtime_data = arguments.models
    archives = compile_model(
        estimator_graph, vocoder_graph, runtime_data, arguments.build_profile, arguments.output_dir
    )

    for component_id, archive in archives.items():
        print(f"Compiled {component_id} MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
