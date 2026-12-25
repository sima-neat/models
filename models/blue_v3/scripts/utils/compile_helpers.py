"""Support compile.py for BlueV3: denoising trajectories, output errors, MPK audit, and output packaging."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from model_registry.fetch import sha256_file
from model_utils.compile import read_mpk_manifest
from model_utils.onnx_graph import open_session
from runtime_inputs import MAX_SEQUENCE_LENGTH, ROPE_TABLE_KEY, build_time_table, load_voice, pack_rope_input
from surgery import (
    DENOISING_STEPS,
    EXPANDED_LENGTH,
    LATENT_CHANNELS,
    LATENT_LENGTH,
    VOCODER_INPUTS,
    VOCODER_OUTPUTS,
)
from vector_contract import COMPILED_INPUT_SHAPES, COMPILED_OUTPUT_SHAPES

COMPILE_REPORT = "compile-report.json"
# Each component's compiled NCHW interface, in graph order.
COMPONENTS: dict[str, dict[str, Any]] = {
    "vector_estimator": {"inputs": dict(COMPILED_INPUT_SHAPES), "outputs": dict(COMPILED_OUTPUT_SHAPES)},
    "vocoder": {"inputs": VOCODER_INPUTS, "outputs": VOCODER_OUTPUTS},
}


@dataclass(frozen=True, eq=False)
class Conditioning:
    """The estimator's NCHW inputs for one prompt, apart from the latent that changes with each step."""

    ids: list[int]
    frames: int
    noise: np.ndarray
    times: np.ndarray
    shared: dict[str, np.ndarray]
    # Conditional, then unconditional.
    branches: tuple[dict[str, np.ndarray], dict[str, np.ndarray]]


def estimator_conditioning(prompt: str, runtime_dir: Path, seed: int) -> Conditioning:
    """Run the packaged text models on a phoneme string, as the application does before the first step."""
    vocabulary = json.loads((runtime_dir / "vocab.json").read_text(encoding="utf-8"))["char_to_id"]
    ids = [vocabulary[character] for character in prompt]
    speed = json.loads((runtime_dir / "noa.json").read_text(encoding="utf-8"))["speed_scale"]["en"]
    style, duration_style = load_voice(runtime_dir / "noa.json")
    feeds = {"text_ids": np.asarray([ids], np.int64), "text_mask": np.ones((1, 1, len(ids)), np.float32)}

    duration = open_session(runtime_dir / "duration_predictor_style.onnx")
    seconds = duration.run(None, {**feeds, "style_dp": duration_style})[0] / speed
    frames = (int(seconds.item() * 44100) + 3071) // 3072
    if not 1 <= frames <= MAX_SEQUENCE_LENGTH:
        raise ValueError(f"unexpected verification duration of {frames} frames")

    encoder = open_session(runtime_dir / "text_encoder.onnx")
    (text,) = encoder.run(None, {**feeds, "style_ttl": style})
    embedding = np.zeros(COMPILED_INPUT_SHAPES["text_emb"], np.float32)
    embedding[..., : len(ids)] = text[:, :, None, :]
    latent_mask = np.zeros(COMPILED_INPUT_SHAPES["latent_mask"], np.float32)
    latent_mask[..., :frames] = 1
    text_mask = np.zeros(COMPILED_INPUT_SHAPES["text_mask"], np.float32)
    text_mask[:, : len(ids)] = 1
    noise = np.zeros(COMPILED_INPUT_SHAPES["noisy_latent"], np.float32)
    noise[..., :frames] = np.random.RandomState(seed).randn(1, LATENT_CHANNELS, 1, frames)

    with np.load(runtime_dir / "blue_v3_runtime_data.npz") as data:
        times = build_time_table(DENOISING_STEPS, data["time_frequencies"])
        rope = pack_rope_input(data[ROPE_TABLE_KEY], latent_mask, text_mask)
        conditional = {
            "text_emb": embedding,
            "style_ttl": style_nchw(style),
            "style_key": style_nchw(data["conditional_style_key"]),
        }
        unconditional = {
            "text_emb": np.broadcast_to(data["unconditional_text"].reshape(1, 256, 1, 1), embedding.shape),
            "style_ttl": style_nchw(data["unconditional_style_value"]),
            "style_key": style_nchw(data["unconditional_style_key"]),
        }

    shared = {"latent_mask": latent_mask, "text_mask": text_mask, "rope_tables": rope}
    return Conditioning(ids, frames, noise, times, shared, (conditional, unconditional))


def style_nchw(value: np.ndarray) -> np.ndarray:
    return value.transpose(0, 2, 1)[:, :, None, :]


def denoise(conditioning: Conditioning, run: Callable[[dict[str, np.ndarray]], np.ndarray]) -> np.ndarray:
    """Integrate all guided steps with one estimator, given as a function from its inputs to its velocity."""
    latent = conditioning.noise.copy()
    for time in conditioning.times:
        step = {"noisy_latent": latent, "time_sinusoidal": time, **conditioning.shared}
        conditional, unconditional = (run({**step, **branch}) for branch in conditioning.branches)
        latent += (4 * conditional - 3 * unconditional) / DENOISING_STEPS * conditioning.shared["latent_mask"]

    return latent


def save_guidance(path: Path, conditioning: Conditioning, seed: int, predictions: list[np.ndarray]) -> None:
    """Save the float velocities as [step, guidance slot, frame, channel], with the IDs and seed that led to them."""
    velocities = np.stack(predictions).reshape(DENOISING_STEPS, 2, conditioning.frames, LATENT_CHANNELS)
    np.savez(path, ids=conditioning.ids, seed=seed, velocities=velocities)


def waveform_width(frames: int) -> int:
    """Vocoder output columns that hold the audio of this many latent frames."""
    return frames * (EXPANDED_LENGTH // LATENT_LENGTH)


def signal_to_noise_db(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Reject missing or corrupt signals before computing the ratio."""
    if reference.shape != candidate.shape or not reference.size:
        raise ValueError(f"expected a nonempty output matching {reference.shape}, got {candidate.shape}")
    for value in (reference, candidate):
        if not np.isfinite(value).all() or not np.any(value):
            raise ValueError("missing or non-finite signal during quantized verification")

    signal = np.linalg.norm(reference.astype(np.float64))
    error = np.linalg.norm(reference.astype(np.float64) - candidate)

    return float(-20 * np.log10(max(error / signal, np.finfo(np.float64).eps)))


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

    contract = COMPONENTS[component_id]
    expected_inputs = {
        name: int(np.prod(shape, dtype=np.int64)) * 4 * batch_size for name, shape in contract["inputs"].items()
    }
    actual_inputs = {item.get("name"): item.get("size") for item in manifest.get("input_nodes", [])}
    if actual_inputs != expected_inputs:
        raise RuntimeError(f"public input contract mismatch: {actual_inputs} != {expected_inputs}")

    expected_outputs = [int(np.prod(shape, dtype=np.int64)) * 4 * batch_size for shape in contract["outputs"].values()]
    actual_outputs = [item.get("size") for item in plugins[-1].get("output_nodes", [])]
    if actual_outputs != expected_outputs:
        raise RuntimeError(f"public output contract mismatch: {actual_outputs} != {expected_outputs}")

    return {"elf": elfs[0], "mla_plugins": len(mla), "output_sizes": actual_outputs}


def save_outputs(
    work_dir: Path,
    output_dir: Path,
    graphs: dict[str, Path],
    runtime_dir: Path,
    graph_names: Sequence[str],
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
        "runtime_files": save_runtime_files(runtime_dir, output_dir, archives["vocoder"]),
    }
    write_json(output_dir / "compile-outputs.json", outputs)

    report = {
        "model_id": model_id,
        "build_profile_id": profile_id,
        "compiler_version": compiler_version,
        "source_sha256": {
            name: sha256_file(graph)[0] for name, graph in zip(graph_names, graphs.values(), strict=True)
        },
        "components": reports,
    }
    write_json(output_dir / COMPILE_REPORT, report)

    return archives


def save_runtime_files(runtime_dir: Path, output_dir: Path, vocoder: Path) -> list[dict[str, str]]:
    """Ship the runtime folder and the vocoder's change notice, and return their runtime_files entries."""
    shipped = shutil.copytree(runtime_dir, output_dir / "blue_v3")
    # The package ZIP omits the model page's attribution. OpenRAIL-M section 4(c) requires a change notice.
    notice = output_dir / "licenses" / "NOTICE"
    notice.parent.mkdir()
    notice.write_text(
        f"BlueV3 vocoder changes ({vocoder.name})\n\n"
        "SiMa.ai rewrote, quantized and compiled the vocoder for Modalix.\n"
        "The vocoder is derived from Supertonic 3. See LICENSE.OpenRAIL-M.\n",
        encoding="utf-8",
    )

    files = [path for path in sorted(shipped.rglob("*")) if path.is_file()]
    return [
        {"path": path.relative_to(output_dir).as_posix(), "sha256": sha256_file(path)[0]} for path in [*files, notice]
    ]


def write_json(path: Path, document: dict[str, Any]) -> None:
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
