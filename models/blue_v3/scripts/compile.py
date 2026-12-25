#!/usr/bin/env python3
"""Quantize, verify, and compile BlueV3's vector estimator and vocoder into Modalix MPKs.

See docs/getting-started.md for setup and commands, and docs/local-development.md to assemble a local package.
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
    audit_float32_single_mla_mpk,
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    run_in_subprocess,
    temporary_build_dir,
)
from model_utils.onnx_graph import open_session
from quantize import quantization_config
from runtime_inputs import CHECK_PHONEMES, stage_runtime_files
from utils.compile_helpers import (
    COMPILE_REPORT,
    COMPONENTS,
    denoise,
    estimator_conditioning,
    save_guidance,
    save_outputs,
    signal_to_noise_db,
    to_nchw,
    to_nhwc,
    waveform_width,
    write_json,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "blue_v3"
COMPILER_VERSION = resolve_model_compiler(MODEL_DIR.parents[1])["version"]
COMPONENT_IDS = ("vector_estimator", "vocoder")
# BlueTTS's English phonemes for "Good morning, how are you?" and "Please close the door."
PROMPTS = (CHECK_PHONEMES, "<en>plˈiːz klˈoʊz ðə dˈɔːɹ.</en>")
# The first chunk's seed in the accuracy protocol.
SEED = 11


def compile_model(models: list[Path], profile_id: str, output_dir: Path) -> dict[str, Path]:
    """Compile each component in its own process, then package both MPKs with the runtime files."""
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    estimator_graph, vocoder_graph, *runtime_files = models
    graphs = {"vector_estimator": estimator_graph, "vocoder": vocoder_graph}
    parameters = {
        component_id: component_parameters(MODEL_DIR, profile_id, component_id) for component_id in COMPONENT_IDS
    }

    with temporary_build_dir() as temporary_dir:
        runtime_dir = temporary_dir / "runtime"
        # Declared names, because a resolved path may be a content-addressed file without one.
        stage_runtime_files(zip(conversion_outputs(MODEL_DIR)[2:], runtime_files, strict=True), runtime_dir)

        # The vocoder's check decodes the latents the estimator's check saved, so the order matters.
        for component_id in COMPONENT_IDS:
            run_in_subprocess(
                compile_component,
                component_id=component_id,
                graph=graphs[component_id],
                runtime_dir=runtime_dir,
                latents_dir=temporary_dir,
                work_dir=temporary_dir / component_id,
                profile_id=profile_id,
                parameters=parameters[component_id],
            )

        return save_outputs(
            temporary_dir,
            output_dir,
            graphs,
            runtime_dir,
            graph_names=conversion_outputs(MODEL_DIR)[:2],
            model_id=MODEL_ID,
            profile_id=profile_id,
            compiler_version=COMPILER_VERSION,
        )


def compile_component(
    component_id: str,
    graph: Path,
    runtime_dir: Path,
    latents_dir: Path,
    work_dir: Path,
    profile_id: str,
    parameters: dict[str, Any],
) -> None:
    """Quantize, verify and compile one converted graph into work_dir. compile_model runs it in its own process."""
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    model_name = mpk_filename(load_metadata(MODEL_DIR), profile_id, component_id).removesuffix("_mpk.tar.gz")
    batch_size = _batch_size(parameters)

    quantized = quantize_component(graph, component_id, model_name, parameters)
    if component_id == "vector_estimator":
        verification = verify_estimator(graph, quantized, runtime_dir, latents_dir)
    else:
        verification = verify_vocoder(graph, quantized, latents_dir)
    logging.info("%s verification: %s", component_id, verification)

    build_dir = work_dir / "compiled"
    build_dir.mkdir(parents=True)
    quantized.compile(
        output_path=str(build_dir),
        batch_size=batch_size,
        log_level=compiler_log_level(),
        # Not the compiler's default. BF16 holds 8 significant bits, too few for the sums inside a LayerNorm whose
        # error each of the eight steps passes on. No build of this recipe was measured without it.
        layer_norm_use_fp32_intermediates=True,
    )
    archive = find_one_mpk(build_dir)

    def batched(shape: tuple[int, ...]) -> tuple[int, ...]:
        # Every converted shape starts with one, and the MPK stacks batch_size of them.
        return (batch_size, *shape[1:])

    contract = COMPONENTS[component_id]
    audit_float32_single_mla_mpk(
        archive,
        {name: batched(shape) for name, shape in contract["inputs"].items()},
        [batched(shape) for shape in contract["outputs"].values()],
        # BF16 activations end in a cast to float32.
        output_kernel="cast_transform",
    )

    report = {
        "derived_graph_sha256": sha256_file(graph)[0],
        "mpk": archive.name,
        "batch_size": batch_size,
        "quantized_verification": verification,
    }
    write_json(work_dir / COMPILE_REPORT, report)


def _batch_size(parameters: dict[str, Any]) -> int:
    """Input sets one call takes, stacked on a leading axis."""
    batch_size = int(parameters.get("batch_size", 1))
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, found {batch_size}")

    return batch_size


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


def verify_estimator(graph: Path, quantized: Any, runtime_dir: Path, latents_dir: Path) -> list[dict[str, float]]:
    """Denoise each prompt with the float and the quantized estimator, and save both latents for the vocoder."""
    reference = open_session(graph)
    results = []
    for index, prompt in enumerate(PROMPTS):
        conditioning = estimator_conditioning(prompt, runtime_dir, SEED)
        frames = conditioning.frames
        predictions = []

        def predict(inputs: dict[str, np.ndarray]) -> np.ndarray:
            (velocity,) = reference.run(None, inputs)
            predictions.append(velocity[0, :, 0, :frames].T)
            return velocity

        expected = denoise(conditioning, predict)
        actual = denoise(conditioning, lambda inputs: execute(quantized, "vector_estimator", inputs))
        if index == 0:
            # The compiler adds the batch axis after this check. accuracy.py compares both compiled slots
            # with these float predictions, without shipping the float estimator.
            save_guidance(runtime_dir / "guidance.npz", conditioning, SEED, predictions)
        np.savez(latents_dir / f"latents-{index}.npz", expected=expected, actual=actual, frames=frames)

        score = signal_to_noise_db(expected[..., :frames], actual[..., :frames])
        if score <= 0:
            raise RuntimeError(f"latent error reaches signal level on prompt {index}: {score:.2f} dB")
        results.append({"latent_snr_db": score})

    return results


def verify_vocoder(graph: Path, quantized: Any, latents_dir: Path) -> list[dict[str, float]]:
    """Decode the saved latents, so each waveform's error includes the estimator's."""
    reference = open_session(graph)
    results = []
    for index in range(len(PROMPTS)):
        with np.load(latents_dir / f"latents-{index}.npz") as latents:
            width = waveform_width(int(latents["frames"]))
            (expected,) = reference.run(None, {"latent": latents["expected"]})
            actual = execute(quantized, "vocoder", {"latent": latents["actual"]})
        # A small phase shift can dominate sample error. Intelligibility is measured on the DevKit.
        results.append({"waveform_snr_db": signal_to_noise_db(expected[..., :width], actual[..., :width])})

    return results


def execute(quantized: Any, component_id: str, inputs: dict[str, np.ndarray]) -> np.ndarray:
    from afe.apis.defines import InputName

    feeds = {InputName(name): to_nhwc(inputs[name]) for name in COMPONENTS[component_id]["inputs"]}
    (output,) = quantized.execute(inputs=feeds, use_jax=True)
    (shape,) = COMPONENTS[component_id]["outputs"].values()

    return to_nchw(output, shape).astype(np.float32)


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    archives = compile_model(arguments.models, arguments.build_profile, arguments.output_dir)

    for component_id, archive in archives.items():
        print(f"Compiled {component_id} MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
