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

import json
import logging
import multiprocessing
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from graph_tools import compare
from model_registry.dependencies import resolve_model_compiler
from model_registry.model import conversion_outputs, mpk_filename
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    read_mpk_manifest,
    temporary_build_dir,
)
from quantize import quantization_config
from runtime_inputs import MAX_SEQUENCE_LENGTH, build_time_table, pack_rope_input
from surgery import DENOISING_STEPS, sha256
from vector_contract import COMPILED_INPUT_SHAPES, COMPILED_OUTPUT_SHAPES
from vocoder_surgery import EXPANDED_LENGTH, LATENT_CHANNELS, LATENT_LENGTH, PCM_PER_FRAME

if TYPE_CHECKING:
    from afe.apis.defines import InputName

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "supertonic_3"
COMPILER_VERSION = resolve_model_compiler(MODEL_DIR.parents[1])["version"]
COMPONENT_IDS = ("vector_estimator", "vocoder")
# One seeded synthetic sample compares the quantized graph with the float graph.
VERIFICATION_SEED = 1101
COMPILE_REPORT = "compile-report.json"

COMPONENTS: dict[str, dict[str, Any]] = {
    "vector_estimator": {
        "inputs": dict(COMPILED_INPUT_SHAPES),
        "outputs": dict(COMPILED_OUTPUT_SHAPES),
    },
    "vocoder": {
        "inputs": {"latent": (1, LATENT_CHANNELS, 1, LATENT_LENGTH)},
        "outputs": {"wav_frames": (1, PCM_PER_FRAME, 1, EXPANDED_LENGTH)},
    },
}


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
            _run_phase(
                f"Supertonic {component_id} compilation",
                _component_phase,
                graph=graphs[component_id],
                runtime_data=runtime_data,
                temporary_dir=temporary_dir,
                profile_id=profile_id,
                component_id=component_id,
                parameters=parameters[component_id],
            )
        return _write_outputs(temporary_dir, graphs, runtime_data, profile_id, output_dir)


def _component_phase(
    graph: Path,
    runtime_data: Path,
    temporary_dir: Path,
    profile_id: str,
    component_id: str,
    parameters: dict[str, Any],
) -> None:
    """Quantize, verify and compile one converted graph into <temporary_dir>/<component_id>/."""
    work_dir = temporary_dir / component_id
    model_name = mpk_filename(load_metadata(MODEL_DIR), profile_id, component_id).removesuffix("_mpk.tar.gz")
    inputs = _verification_inputs(component_id, runtime_data)
    _, quantized, afe_inputs = _load_and_quantize(graph, component_id, model_name, parameters, inputs)
    verification = _verify_quantized(graph, component_id, quantized, inputs, afe_inputs)
    build_dir = work_dir / "compiled"
    build_dir.mkdir(parents=True)
    batch_size = _batch_size(parameters)
    archive, audit = _compile(quantized, build_dir, component_id, batch_size)
    report = {
        "derived_graph_sha256": sha256(graph),
        "mpk": archive.name,
        "batch_size": batch_size,
        "quantized_verification": verification,
        "mpk_audit": audit,
    }
    (work_dir / COMPILE_REPORT).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_and_quantize(
    graph: Path,
    component_id: str,
    model_name: str,
    parameters: dict[str, Any],
    physical_inputs: dict[str, np.ndarray],
) -> tuple[Any, Any, dict[InputName, np.ndarray]]:
    from afe.apis.defines import InputName, gen2_target
    from afe.apis.loaded_net import load_model
    from afe.load.importers.general_importer import onnx_source

    contract = COMPONENTS[component_id]
    importer = onnx_source(str(graph), shape_dict=contract["inputs"], layout="NCHW")
    loaded = load_model(importer, target=gen2_target)
    afe_inputs = {InputName(name): _to_afe_layout(physical_inputs[name]) for name in contract["inputs"]}
    quantized = loaded.quantize(
        calibration_data=None,
        quantization_config=quantization_config(parameters),
        model_name=model_name,
        log_level=compiler_log_level(),
    )
    return loaded, quantized, afe_inputs


def _compile(quantized: Any, build_dir: Path, component_id: str, batch_size: int) -> tuple[Path, dict[str, Any]]:
    """Compile into build_dir; return the MPK and its audit, which the compile report records."""
    quantized.compile(
        output_path=str(build_dir),
        batch_size=batch_size,
        log_level=compiler_log_level(),
        layer_norm_use_fp32_intermediates=True,
    )
    archive = find_one_mpk(build_dir)
    return archive, audit_mpk(archive, component_id, batch_size)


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


def _batch_size(parameters: dict[str, Any]) -> int:
    """Input sets one call takes, stacked on a leading axis."""
    batch_size = int(parameters.get("batch_size", 1))
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, found {batch_size}")
    return batch_size


def _to_afe_layout(value: np.ndarray) -> np.ndarray:
    if value.ndim != 4:
        raise ValueError(f"expected rank-4 NCHW input, found {value.shape}")
    return np.ascontiguousarray(value.transpose(0, 2, 3, 1), dtype=np.float32)


def _verification_inputs(component_id: str, runtime_data: Path) -> dict[str, np.ndarray]:
    """One seeded synthetic input set with the masks, step table and rotary tables the engine builds."""
    rng = np.random.default_rng(VERIFICATION_SEED)
    shapes = COMPONENTS[component_id]["inputs"]
    if component_id == "vocoder":
        return {"latent": rng.standard_normal(shapes["latent"], dtype=np.float32)}

    latent_mask = np.zeros(shapes["latent_mask"], dtype=np.float32)
    latent_mask[..., : MAX_SEQUENCE_LENGTH - 32] = 1.0
    text_mask = np.zeros(shapes["text_mask"], dtype=np.float32)
    text_mask[:, : MAX_SEQUENCE_LENGTH - 64, ...] = 1.0
    with np.load(runtime_data) as archive:
        style_key = np.asarray(archive["conditional_style_key"], dtype=np.float32)
        rope_bank = np.asarray(archive["rope_sin_cos_by_length"], dtype=np.float32)
    inputs = {
        "noisy_latent": rng.standard_normal(shapes["noisy_latent"], dtype=np.float32),
        "text_emb": rng.standard_normal(shapes["text_emb"], dtype=np.float32),
        "style_ttl": rng.standard_normal(shapes["style_ttl"], dtype=np.float32),
        "style_key": np.ascontiguousarray(style_key.transpose(0, 2, 1)[:, :, None, :]),
        "latent_mask": latent_mask,
        "text_mask": text_mask,
        "time_sinusoidal": build_time_table(DENOISING_STEPS)[0],
        "rope_tables": pack_rope_input(rope_bank, latent_mask, text_mask),
    }
    for name, shape in shapes.items():
        if inputs[name].shape != shape:
            raise RuntimeError(f"{name} shape {inputs[name].shape} != {shape}")
    return inputs


def _metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    result = compare(reference, candidate)
    if not result["shape_equal"]:
        raise RuntimeError(f"verification shape mismatch: {np.shape(reference)} != {np.shape(candidate)}")
    if not result["finite"]:
        raise RuntimeError("verification produced a non-finite tensor")
    return {
        name: result[name]
        for name in ("shape", "cosine_similarity", "relative_l2", "mean_absolute_error", "max_absolute_error")
    }


def _to_nchw(value: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Return a quantized output in the graph's NCHW layout, whichever layout AFE returns."""
    value = np.asarray(value)
    if value.shape == shape:
        return value
    batch, channels, height, width = shape
    if value.shape == (batch, height, width, channels):
        return value.transpose(0, 3, 1, 2)
    raise RuntimeError(f"unexpected quantized output shape {value.shape} for {shape}")


def _verify_quantized(
    graph: Path,
    component_id: str,
    quantized: Any,
    physical_inputs: dict[str, np.ndarray],
    afe_inputs: dict[InputName, np.ndarray],
) -> list[dict[str, Any]]:
    """Compare the quantized graph with the float graph on the verification sample.

    ONNX Runtime runs the float graph, because the compiler's own float execution of this graph fails.
    """
    import onnxruntime as ort

    session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    reference = session.run(None, {name: physical_inputs[name] for name in COMPONENTS[component_id]["inputs"]})
    candidate = list(quantized.execute(inputs=afe_inputs, use_jax=True))
    if len(reference) != len(candidate):
        raise RuntimeError(f"output count mismatch: {len(reference)} != {len(candidate)}")
    shapes = COMPONENTS[component_id]["outputs"].values()
    return [
        _metrics(expected, _to_nchw(actual, shape))
        for expected, actual, shape in zip(reference, candidate, shapes, strict=True)
    ]


def audit_mpk(archive: Path, component_id: str, batch_size: int = 1) -> dict[str, Any]:
    names, manifest = read_mpk_manifest(archive)
    plugins = sorted(manifest.get("plugins", []), key=lambda item: item.get("sequence", 0))
    mla = [item for item in plugins if str(item.get("processor", "")).upper() == "MLA"]
    host = [item for item in plugins if str(item.get("processor", "")).upper() in {"A65", "APU", "CPU"}]
    elfs = [name for name in names if name.endswith(".elf")]
    shared = [name for name in names if name.endswith(".so") or ".so." in name]
    if len(mla) != 1 or len(elfs) != 1 or host or shared:
        raise RuntimeError(
            f"invalid {component_id} MPK: MLA={len(mla)}, ELF={len(elfs)}, host={len(host)}, shared_objects={shared}"
        )
    expected_inputs = {
        name: int(np.prod(shape, dtype=np.int64)) * 4 * batch_size
        for name, shape in COMPONENTS[component_id]["inputs"].items()
    }
    actual_inputs = {item.get("name"): item.get("size") for item in manifest.get("input_nodes", [])}
    if actual_inputs != expected_inputs:
        raise RuntimeError(f"public input contract mismatch: {actual_inputs} != {expected_inputs}")
    terminal = plugins[-1] if plugins else {}
    expected_outputs = [
        int(np.prod(shape, dtype=np.int64)) * 4 * batch_size for shape in COMPONENTS[component_id]["outputs"].values()
    ]
    actual_outputs = [item.get("size") for item in terminal.get("output_nodes", [])]
    if actual_outputs != expected_outputs:
        raise RuntimeError(f"public output contract mismatch: {actual_outputs} != {expected_outputs}")
    return {"elf": elfs[0], "mla_plugins": len(mla), "output_sizes": actual_outputs}


def _execute_phase(target: Callable[..., None], arguments: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    try:
        target(**arguments)
    except SystemExit as error:
        # AFE reports a failed quantization or compilation by raising SystemExit(), which exits with code 0.
        raise RuntimeError(f"{target.__name__} stopped in AFE; the AFE log above names the cause") from error


def _run_phase(name: str, target: Callable[..., None], **arguments: Any) -> None:
    """Run one phase in its own process, so each component's compiler memory is released before the next."""
    logging.info("Starting %s", name)
    process = multiprocessing.get_context("spawn").Process(name=name, target=_execute_phase, args=(target, arguments))
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{name} failed with exit code {process.exitcode}")
    logging.info("Completed %s", name)


def _write_outputs(
    temporary_dir: Path, graphs: dict[str, Path], runtime_data: Path, profile_id: str, output_dir: Path
) -> dict[str, Path]:
    """Copy each MPK to <output_dir>/<component>/ and write compile-outputs.json and the compile report."""
    archives: dict[str, Path] = {}
    reports: dict[str, dict[str, Any]] = {}
    output_dir.mkdir(parents=True)
    for component_id in COMPONENT_IDS:
        work_dir = temporary_dir / component_id
        reports[component_id] = json.loads((work_dir / COMPILE_REPORT).read_text(encoding="utf-8"))
        component_dir = output_dir / component_id
        component_dir.mkdir()
        archives[component_id] = component_dir / reports[component_id]["mpk"]
        shutil.copyfile(work_dir / "compiled" / reports[component_id]["mpk"], archives[component_id])
    estimator_name, vocoder_name, runtime_data_name = conversion_outputs(MODEL_DIR)
    graph_names = {"vector_estimator": estimator_name, "vocoder": vocoder_name}
    # The engine reads these tables at run time; they come from the same conversion as the compiled graphs.
    packaged_runtime_data = output_dir / runtime_data_name
    shutil.copyfile(runtime_data, packaged_runtime_data)
    outputs = {
        "model_id": MODEL_ID,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": [
            {
                "component_id": component_id,
                "mpk_path": f"{component_id}/{archives[component_id].name}",
                "mpk_sha256": sha256(archives[component_id]),
            }
            for component_id in COMPONENT_IDS
        ],
        "derived_graphs": [
            {"component_id": component_id, "sha256": reports[component_id]["derived_graph_sha256"]}
            for component_id in COMPONENT_IDS
        ],
        # The package carries the runtime tables beside the MPKs they were derived with.
        "runtime_files": [{"path": runtime_data_name, "sha256": sha256(packaged_runtime_data)}],
    }
    (output_dir / "compile-outputs.json").write_text(json.dumps(outputs, indent=2, sort_keys=True) + "\n", "utf-8")
    report = {
        "model_id": MODEL_ID,
        "build_profile_id": profile_id,
        "compiler_version": COMPILER_VERSION,
        "source_sha256": {graph_names[component_id]: sha256(graphs[component_id]) for component_id in COMPONENT_IDS},
        "runtime_data_sha256": sha256(packaged_runtime_data),
        "components": reports,
    }
    (output_dir / COMPILE_REPORT).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return archives


if __name__ == "__main__":
    raise SystemExit(main())
