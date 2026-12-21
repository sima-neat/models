"""Support compile.py for Supertonic 3: the process each component compiles in, its verification sample and output
errors, the audit of its MPK, and the files a build writes.

It handles arrays, paths and the MPK's manifest, and never a Model Compiler object.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from graph_tools import compare
from model_registry.fetch import sha256_file
from model_utils.compile import read_mpk_manifest
from runtime_inputs import MAX_SEQUENCE_LENGTH, build_time_table, pack_rope_input
from surgery import DENOISING_STEPS
from vector_contract import COMPILED_INPUT_SHAPES, COMPILED_OUTPUT_SHAPES
from vocoder_surgery import EXPANDED_LENGTH, LATENT_CHANNELS, LATENT_LENGTH, PCM_PER_FRAME

COMPILE_REPORT = "compile-report.json"
# Each component's compiled NCHW interface, in graph order.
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


def run_in_subprocess(target: Callable[..., None], component_id: str, **arguments: Any) -> None:
    """Run target(component_id, **arguments) in a new process and raise when it fails.

    The component's compiler memory is released before the next one starts. target and its arguments must pickle.
    """
    name = f"{target.__name__} for {component_id}"
    logging.info("Starting %s", name)

    process = multiprocessing.get_context("spawn").Process(
        name=name, target=run_worker, args=(target, component_id, arguments)
    )
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"{name} failed with exit code {process.exitcode}")

    logging.info("Completed %s", name)


def run_worker(target: Callable[..., None], component_id: str, arguments: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    try:
        target(component_id, **arguments)
    except SystemExit as error:
        # AFE reports a failed quantization or compilation by raising SystemExit(), which exits with code 0.
        raise RuntimeError(
            f"{target.__name__} for {component_id} stopped in AFE; the AFE log above names the cause"
        ) from error


def estimator_sample(shapes: dict[str, tuple[int, ...]], runtime_data: Path, seed: int) -> dict[str, np.ndarray]:
    """One seeded synthetic input set with the masks, step table and rotary tables the application builds."""
    rng = np.random.default_rng(seed)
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


def reference_outputs(graph: Path, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
    """The float graph's outputs in ONNX Runtime."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])

    return session.run(None, inputs)


def to_nhwc(value: np.ndarray) -> np.ndarray:
    if value.ndim != 4:
        raise ValueError(f"expected rank-4 NCHW input, found {value.shape}")

    return np.ascontiguousarray(value.transpose(0, 2, 3, 1), dtype=np.float32)


def to_nchw(value: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Return a quantized output in the graph's NCHW layout, whichever layout the compiler returns."""
    value = np.asarray(value)
    if value.shape == shape:
        return value

    batch, channels, height, width = shape
    if value.shape == (batch, height, width, channels):
        return value.transpose(0, 3, 1, 2)

    raise RuntimeError(f"unexpected quantized output shape {value.shape} for {shape}")


def output_errors(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    """The error of one quantized output against the float graph's, as the compile report records it."""
    result = compare(reference, candidate)
    if not result["shape_equal"]:
        raise RuntimeError(f"verification shape mismatch: {np.shape(reference)} != {np.shape(candidate)}")

    if not result["finite"]:
        raise RuntimeError("verification produced a non-finite tensor")

    return {
        name: result[name]
        for name in ("shape", "cosine_similarity", "relative_l2", "mean_absolute_error", "max_absolute_error")
    }


def audit_mpk(archive: Path, component_id: str, batch_size: int = 1) -> dict[str, Any]:
    """Require the whole component on one MLA segment and its float32 interface, and return the report's audit."""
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


def save_outputs(
    work_dir: Path,
    output_dir: Path,
    graphs: dict[str, Path],
    runtime_data: Path,
    converted_names: Sequence[str],
    model_id: str,
    profile_id: str,
    compiler_version: str,
) -> dict[str, Path]:
    """Copy each MPK to <output_dir>/<component>/ and write compile-outputs.json and the compile report."""
    archives: dict[str, Path] = {}
    reports: dict[str, dict[str, Any]] = {}
    output_dir.mkdir(parents=True)
    for component_id in graphs:
        build = work_dir / component_id
        reports[component_id] = json.loads((build / COMPILE_REPORT).read_text(encoding="utf-8"))
        component_dir = output_dir / component_id
        component_dir.mkdir()
        archives[component_id] = component_dir / reports[component_id]["mpk"]
        shutil.copyfile(build / "compiled" / reports[component_id]["mpk"], archives[component_id])

    # Declared names, because a resolved path may be a content-addressed file without one.
    *graph_names, runtime_data_name = converted_names
    # The engine reads these tables at run time. They come from the same conversion as the compiled graphs.
    packaged_runtime_data = output_dir / runtime_data_name
    shutil.copyfile(runtime_data, packaged_runtime_data)
    runtime_data_sha256 = sha256_file(packaged_runtime_data)[0]

    outputs = {
        "model_id": model_id,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": [
            {
                "component_id": component_id,
                "mpk_path": f"{component_id}/{archive.name}",
                "mpk_sha256": sha256_file(archive)[0],
            }
            for component_id, archive in archives.items()
        ],
        "derived_graphs": [
            {"component_id": component_id, "sha256": report["derived_graph_sha256"]}
            for component_id, report in reports.items()
        ],
        # The package carries the runtime tables beside the MPKs they were derived with.
        "runtime_files": [{"path": runtime_data_name, "sha256": runtime_data_sha256}],
    }
    write_json(output_dir / "compile-outputs.json", outputs)

    report = {
        "model_id": model_id,
        "build_profile_id": profile_id,
        "compiler_version": compiler_version,
        "source_sha256": {
            name: sha256_file(graph)[0] for name, graph in zip(graph_names, graphs.values(), strict=True)
        },
        "runtime_data_sha256": runtime_data_sha256,
        "components": reports,
    }
    write_json(output_dir / COMPILE_REPORT, report)

    return archives


def write_json(path: Path, document: dict[str, Any]) -> None:
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
