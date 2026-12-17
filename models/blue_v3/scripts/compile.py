#!/usr/bin/env python3
"""Quantize, verify, and compile BlueV3's converted vector estimator and vocoder."""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from model_registry.compile_script import compiler_log_level, parse_arguments, read_mpk_manifest
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import resolve_model_compiler
from model_registry.model import load_model as load_metadata
from model_registry.model import mpk_filename
from runtime_inputs import CHECK_PHONEMES, MAX_SEQUENCE_LENGTH, build_time_table, pack_rope_input
from surgery import (
    DENOISING_STEPS,
    EXPANDED_LENGTH,
    LATENT_CHANNELS,
    LATENT_LENGTH,
    VOCODER_INPUTS,
    VOCODER_OUTPUTS,
    sha256,
)
from vector_contract import COMPILED_INPUT_SHAPES, COMPILED_OUTPUT_SHAPES

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "blue_v3"
COMPILER_VERSION = resolve_model_compiler(MODEL_DIR.parents[1])["version"]
COMPONENT_IDS = ("vector_estimator", "vocoder")
# BlueTTS's English phonemes for "Good morning, how are you?" and "Please close the door."
PROMPTS = (CHECK_PHONEMES, "<en>plˈiːz klˈoʊz ðə dˈɔːɹ.</en>")
COMPILE_REPORT = "compile-report.json"

COMPONENTS: dict[str, dict[str, Any]] = {
    "vector_estimator": {
        "inputs": dict(COMPILED_INPUT_SHAPES),
        "outputs": dict(COMPILED_OUTPUT_SHAPES),
    },
    "vocoder": {
        "inputs": VOCODER_INPUTS,
        "outputs": VOCODER_OUTPUTS,
    },
}


def _component_parameters(metadata: dict[str, Any], profile_id: str) -> dict[str, dict[str, Any]]:
    """Return each component's build parameters in the build profile."""
    profiles = [profile for profile in metadata["build_profiles"] if profile["id"] == profile_id]
    if len(profiles) != 1:
        raise ValueError(f"model.yaml declares no build profile {profile_id!r}")
    return {binding["id"]: binding["parameters"] for binding in profiles[0]["components"]}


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


def _quantization(parameters: dict[str, Any]) -> Any:
    """BF16 activations need no measured ranges, so neither precision calibrates."""
    from afe.apis.defines import (
        QuantizationParams,
        RequantizationMode,
        SkipCalibration,
        bfloat16_scheme,
        quantization_scheme,
    )

    precision = parameters["precision"]
    if precision == "w8a16":
        return QuantizationParams(
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            requantization_mode=RequantizationMode.sima,
            calibration_method=SkipCalibration(),
            per_token_quant=False,
        )
    if precision == "w16a16":
        return QuantizationParams(
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
            requantization_mode=RequantizationMode.sima,
            calibration_method=SkipCalibration(),
            per_token_quant=False,
        )
    raise ValueError(f"unsupported precision: {precision}")


def _load_and_quantize(
    graph: Path,
    component_id: str,
    model_name: str,
    parameters: dict[str, Any],
) -> Any:
    from afe.apis.defines import gen2_target
    from afe.apis.loaded_net import load_model
    from afe.load.importers.general_importer import onnx_source

    contract = COMPONENTS[component_id]
    importer = onnx_source(str(graph), shape_dict=contract["inputs"], layout="NCHW")
    loaded = load_model(importer, target=gen2_target)
    return loaded.quantize(
        calibration_data=None,
        quantization_config=_quantization(parameters),
        model_name=model_name,
        log_level=compiler_log_level(),
    )


def _to_nchw(value: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Return a quantized output in the graph's NCHW layout, whichever layout AFE returns."""
    value = np.asarray(value)
    if value.shape == shape:
        return value
    batch, channels, height, width = shape
    if value.shape == (batch, height, width, channels):
        return value.transpose(0, 3, 1, 2)
    raise RuntimeError(f"unexpected quantized output shape {value.shape} for {shape}")


def _stage_assets(paths: list[Path], assets: Path) -> None:
    """Restore the English dictionary filenames expected by the upstream phonemizer."""
    directory = assets / "polyg2p_data"
    directory.mkdir(parents=True)
    for path in paths:
        if path.name == "english.npz":
            with np.load(path) as files:
                for name in ("en.lex", "en.g2p", "en-large.g2p"):
                    (directory / name).write_bytes(files[name].tobytes())
        else:
            shutil.copyfile(path, assets / path.name)


def _execute(quantized: Any, component: str, inputs: dict[str, np.ndarray]) -> np.ndarray:
    from afe.apis.defines import InputName

    feeds = {InputName(name): _to_afe_layout(inputs[name]) for name in COMPONENTS[component]["inputs"]}
    output, = quantized.execute(inputs=feeds, use_jax=True)
    shape, = COMPONENTS[component]["outputs"].values()
    return _to_nchw(output, shape).astype(np.float32)


def _snr(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Reject missing or corrupt signals before computing signal-to-noise ratio in dB."""
    if reference.shape != candidate.shape or not reference.size:
        raise ValueError(f"Expected a nonempty output matching {reference.shape}, got {candidate.shape}")
    for value in (reference, candidate):
        if not np.isfinite(value).all() or not np.any(value):
            raise ValueError("Missing or non-finite signal during quantized verification")
    signal = np.linalg.norm(reference.astype(np.float64))
    error = np.linalg.norm(reference.astype(np.float64) - candidate)
    return float(-20 * np.log10(max(error / signal, np.finfo(np.float64).eps)))


def _session(path: Path) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def _denoise(
    prompt: str, assets: Path, reference: Any, quantized: Any
) -> tuple[np.ndarray, np.ndarray, int]:
    """Run independent float and quantized trajectories with the same voice, noise and masks."""
    voice = json.loads((assets / "noa.json").read_text(encoding="utf-8"))
    vocabulary = json.loads((assets / "vocab.json").read_text(encoding="utf-8"))["char_to_id"]
    ids = [vocabulary[ch] for ch in prompt]
    feeds = {"text_ids": np.asarray([ids], np.int64), "text_mask": np.ones((1, 1, len(ids)), np.float32)}
    style = np.asarray(voice["style_ttl"]["data"], np.float32).reshape(1, 50, 256)
    duration_style = np.asarray(voice["style_dp"]["data"], np.float32).reshape(1, 8, 16)
    duration = _session(assets / "duration_predictor_style.onnx")
    seconds = duration.run(None, {**feeds, "style_dp": duration_style})[0] / voice["speed_scale"]["en"]
    frames = (int(seconds.item() * 44100) + 3071) // 3072
    if not 1 <= frames <= MAX_SEQUENCE_LENGTH:
        raise ValueError(f"Unexpected verification duration of {frames} frames")
    encoder = _session(assets / "text_encoder.onnx")
    text = encoder.run(None, {**feeds, "style_ttl": style})[0]
    embedding = np.pad(text[:, :, None, :], ((0, 0), (0, 0), (0, 0), (0, MAX_SEQUENCE_LENGTH - len(ids))))
    latent_mask = np.zeros(COMPILED_INPUT_SHAPES["latent_mask"], np.float32)
    latent_mask[..., :frames] = 1
    text_mask = np.zeros(COMPILED_INPUT_SHAPES["text_mask"], np.float32)
    text_mask[:, :len(ids)] = 1

    def style_input(value: np.ndarray) -> np.ndarray:
        return value.transpose(0, 2, 1)[:, :, None, :]

    with np.load(assets / "blue_v3_runtime_data.npz") as data:
        times = build_time_table(DENOISING_STEPS, data["time_frequencies"])
        rope = pack_rope_input(data["rope_sin_cos_by_length"], latent_mask, text_mask)
        branches = [
            (embedding, style_input(style), style_input(data["conditional_style_key"])),
            (np.broadcast_to(data["unconditional_text"].reshape(1, 256, 1, 1), embedding.shape),
             style_input(data["unconditional_style_value"]), style_input(data["unconditional_style_key"])),
        ]
    noise = np.zeros(COMPILED_INPUT_SHAPES["noisy_latent"], np.float32)
    # Match the first chunk of the accuracy protocol.
    seed = 11
    noise[..., :frames] = np.random.RandomState(seed).randn(1, LATENT_CHANNELS, 1, frames)

    def integrate(run: Callable[[dict[str, np.ndarray]], np.ndarray]) -> np.ndarray:
        latent = noise.copy()
        for time in times:
            velocities = [
                run({"noisy_latent": latent, "text_emb": text_input, "style_ttl": value, "style_key": key,
                     "latent_mask": latent_mask, "text_mask": text_mask, "time_sinusoidal": time, "rope_tables": rope})
                for text_input, value, key in branches
            ]
            latent += (4 * velocities[0] - 3 * velocities[1]) / DENOISING_STEPS * latent_mask
        return latent

    # The compiler introduces batching after this check. Keep one float trajectory so the DevKit can
    # compare the two deployed slots at identical inputs, without shipping the float estimator.
    predictions = []

    def predict(inputs: dict[str, np.ndarray]) -> np.ndarray:
        velocity = reference.run(None, inputs)[0]
        predictions.append(velocity[0, :, 0, :frames].T)
        return velocity

    expected = integrate(predict)
    if prompt == PROMPTS[0]:
        velocities = np.stack(predictions).reshape(DENOISING_STEPS, 2, frames, LATENT_CHANNELS)
        np.savez(assets / "guidance.npz", ids=ids, seed=seed, velocities=velocities)
    actual = integrate(lambda inputs: _execute(quantized, "vector_estimator", inputs))
    return expected, actual, frames


def _verify(graph: Path, component: str, quantized: Any, assets: Path, temporary: Path) -> list[dict[str, float]]:
    """Pass the two sets of latents between compile processes, so the waveform check includes both errors."""
    reference = _session(graph)
    results = []
    for index, prompt in enumerate(PROMPTS):
        path = temporary / f"latents-{index}.npz"
        if component == "vector_estimator":
            expected, actual, frames = _denoise(prompt, assets, reference, quantized)
            np.savez(path, expected=expected, actual=actual, frames=frames)
            score = _snr(expected[..., :frames], actual[..., :frames])
            if score <= 0:
                raise RuntimeError(f"Latent error reaches signal level on prompt {index}: {score:.2f} dB")
            results.append({"latent_snr_db": score})
        else:
            with np.load(path) as data:
                width = int(data["frames"]) * (EXPANDED_LENGTH // LATENT_LENGTH)
                expected = reference.run(None, {"latent": data["expected"]})[0]
                actual = _execute(quantized, component, {"latent": data["actual"]})
            # A small phase shift can dominate sample error. Intelligibility is measured on the DevKit.
            results.append({"waveform_snr_db": _snr(expected[..., :width], actual[..., :width])})
    logging.info("%s verification: %s", component, results)
    return results


def audit_mpk(archive: Path, component_id: str, batch_size: int = 1) -> dict[str, Any]:
    names, manifest = read_mpk_manifest(archive)
    plugins = sorted(manifest.get("plugins", []), key=lambda item: item.get("sequence", 0))
    mla = [item for item in plugins if str(item.get("processor", "")).upper() == "MLA"]
    host = [item for item in plugins if str(item.get("processor", "")).upper() in {"A65", "APU"}]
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


def _compile(quantized: Any, build_dir: Path, component_id: str, batch_size: int) -> Path:
    quantized.compile(
        output_path=str(build_dir),
        batch_size=batch_size,
        compress=True,
        preserve=True,
        log_level=compiler_log_level(),
        layer_norm_use_fp32_intermediates=True,
    )
    archives = sorted(build_dir.glob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one MPK archive, found {len(archives)}")
    return archives[0]


def _component_phase(
    graph: Path,
    assets: Path,
    temporary_dir: Path,
    profile_id: str,
    component_id: str,
    parameters: dict[str, Any],
) -> None:
    """Quantize, verify and compile one converted graph into <temporary_dir>/<component_id>/."""
    work_dir = temporary_dir / component_id
    model_name = mpk_filename(load_metadata(MODEL_DIR), profile_id, component_id).removesuffix("_mpk.tar.gz")
    quantized = _load_and_quantize(graph, component_id, model_name, parameters)
    verification = _verify(graph, component_id, quantized, assets, temporary_dir)
    build_dir = work_dir / "compiled"
    build_dir.mkdir(parents=True)
    batch_size = _batch_size(parameters)
    archive = _compile(quantized, build_dir, component_id, batch_size)
    report = {
        "derived_graph_sha256": sha256(graph),
        "mpk": archive.name,
        "batch_size": batch_size,
        "quantized_verification": verification,
        "mpk_audit": audit_mpk(archive, component_id, batch_size),
    }
    (work_dir / COMPILE_REPORT).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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


def _ship_supporting_files(assets: Path, output_dir: Path, vocoder: Path) -> list[dict[str, str]]:
    # Keep the conversion's CPU graphs, tables and offline scorer together for both DevKit stages.
    runtime = shutil.copytree(assets, output_dir / "blue_v3")
    # The package ZIP omits the model page's attribution. OpenRAIL-M §4(c) requires a change notice.
    notice = output_dir / "licenses" / "NOTICE"
    notice.parent.mkdir()
    notice.write_text(
        f"BlueV3 vocoder changes ({vocoder.name})\n\n"
        "SiMa.ai rewrote, quantized and compiled the vocoder for Modalix.\n"
        "The vocoder is derived from Supertonic 3. See LICENSE.OpenRAIL-M.\n",
        encoding="utf-8",
    )
    return [
        {"path": path.relative_to(output_dir).as_posix(), "sha256": sha256(path)}
        for path in [*sorted(runtime.rglob("*")), notice] if path.is_file()
    ]


def _write_outputs(
    temporary_dir: Path, graphs: dict[str, Path], assets: Path, profile_id: str, output_dir: Path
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
    estimator_name, vocoder_name, *_ = conversion_outputs(MODEL_DIR)
    graph_names = {"vector_estimator": estimator_name, "vocoder": vocoder_name}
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
        "runtime_files": _ship_supporting_files(assets, output_dir, archives["vocoder"]),
    }
    (output_dir / "compile-outputs.json").write_text(json.dumps(outputs, indent=2, sort_keys=True) + "\n", "utf-8")
    report = {
        "model_id": MODEL_ID,
        "build_profile_id": profile_id,
        "compiler_version": COMPILER_VERSION,
        "source_sha256": {graph_names[component_id]: sha256(graphs[component_id]) for component_id in COMPONENT_IDS},
        "components": reports,
    }
    (output_dir / COMPILE_REPORT).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return archives


def compile_model(
    models: list[Path], profile_id: str, output_dir: Path
) -> dict[str, Path]:
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    parameters = _component_parameters(load_metadata(MODEL_DIR), profile_id)
    graphs = dict(zip(COMPONENT_IDS, models[:2], strict=True))
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        temporary_dir = Path(temporary)
        assets = temporary_dir / "assets"
        _stage_assets(models[2:], assets)
        for component_id in COMPONENT_IDS:
            _run_phase(
                f"BlueV3 {component_id} compilation",
                _component_phase,
                graph=graphs[component_id],
                assets=assets,
                temporary_dir=temporary_dir,
                profile_id=profile_id,
                component_id=component_id,
                parameters=parameters[component_id],
            )
        return _write_outputs(temporary_dir, graphs, assets, profile_id, output_dir)


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    archives = compile_model(
        arguments.models, arguments.build_profile, arguments.output_dir
    )
    for component_id, archive in archives.items():
        logging.info("Compiled %s MPK: %s", component_id, archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
