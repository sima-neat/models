#!/usr/bin/env python3
"""Compile CLIP ViT-B/16's two converted encoders into Modalix MPKs and measure their numerical fidelity.

See docs/getting-started.md for compile setup and docs/local-development.md to assemble a local build.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from calibration import load_images, select_names
from model_registry.model import conversion_outputs
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    run_in_subprocess,
    temporary_build_dir,
)
from quantize import quantization_config
from surgery import COMPONENT_GRAPHS, GRAPH_FILES, PROMPTS_FILE
from utils.compile_helpers import (
    REFERENCE_OUTPUTS,
    OutputError,
    afe_layout,
    audit_mpk,
    component_name,
    precision_label,
    save_outputs,
    save_reference,
    select_output,
    write_fidelity_report,
    write_output_error,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "clip_vit_b_16"
COMPONENT_IDS = tuple(COMPONENT_GRAPHS)


def compile_model(
    converted: dict[str, Path], profile_id: str, fidelity_dataset: Path, output_dir: Path
) -> dict[str, Path]:
    """Compile both encoders and measure their fidelity, from the conversion outputs keyed by file name."""
    parameters = {
        component_id: component_parameters(MODEL_DIR, profile_id, component_id) for component_id in COMPONENT_IDS
    }
    precision = precision_label(parameters)

    fidelity = load_metadata(MODEL_DIR)["numerical_fidelity"]
    seed, offset, samples = (int(fidelity["selection"][key]) for key in ("seed", "offset", "samples"))
    fidelity_names = select_names(fidelity_dataset, seed, offset, samples)

    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    graphs = {component_id: converted[filename] for component_id, filename in GRAPH_FILES.items()}
    with temporary_build_dir() as work:
        run_in_subprocess(
            save_reference,
            graphs=graphs,
            prompts_file=converted[PROMPTS_FILE],
            fidelity_dataset=fidelity_dataset,
            fidelity_names=fidelity_names,
            work=work,
        )
        run_in_subprocess(
            compile_image_encoder,
            graph=graphs["image_encoder"],
            profile_id=profile_id,
            parameters=parameters["image_encoder"],
            fidelity_dataset=fidelity_dataset,
            fidelity_names=fidelity_names,
            work=work,
        )
        run_in_subprocess(
            compile_text_encoder,
            graph=graphs["text_encoder"],
            profile_id=profile_id,
            parameters=parameters["text_encoder"],
            prompts_file=converted[PROMPTS_FILE],
            work=work,
        )

        write_fidelity_report(
            work,
            MODEL_ID,
            profile_id,
            fidelity,
            reference="Converted FP32 image and text encoder ONNX (ONNX Runtime)",
            candidate=f"AFE {precision} image encoder and text encoder (JAX execute)",
        )
        built = {
            component_id: find_one_mpk(work / component_name(MODEL_ID, profile_id, component_id))
            for component_id in COMPONENT_IDS
        }

        return save_outputs(work, output_dir, MODEL_ID, profile_id, graphs, built, converted)


def compile_image_encoder(
    graph: Path,
    profile_id: str,
    parameters: dict[str, Any],
    fidelity_dataset: Path,
    fidelity_names: list[str],
    work: Path,
) -> None:
    name = component_name(MODEL_ID, profile_id, "image_encoder")
    encoder = quantize_component(graph, name, "image_encoder", parameters)
    compile_component(encoder, work / name, "image_encoder")

    images = load_images(fidelity_dataset, fidelity_names).transpose(0, 3, 1, 2)
    with np.load(work / REFERENCE_OUTPUTS, allow_pickle=False) as saved:
        reference = saved["image_embeds"]

    error = OutputError("image_embeds")
    for image, expected in zip(images, reference, strict=True):
        outputs = execute(encoder, "pixel_values", image[None])
        error.add(expected[None], select_output(outputs, "image_encoder", "image_embeds"))
    write_output_error(work, error)


def compile_text_encoder(
    graph: Path, profile_id: str, parameters: dict[str, Any], prompts_file: Path, work: Path
) -> None:
    name = component_name(MODEL_ID, profile_id, "text_encoder")
    encoder = quantize_component(graph, name, "text_encoder", parameters)
    compile_component(encoder, work / name, "text_encoder")

    with np.load(prompts_file, allow_pickle=False) as saved:
        prompts, ends = saved["prompts"], saved["ends"]
    with np.load(work / REFERENCE_OUTPUTS, allow_pickle=False) as saved:
        reference = saved["text_embeds"]

    error = OutputError("text_embeds")
    for prompt, end, expected in zip(prompts, ends, reference, strict=True):
        outputs = execute(encoder, "token_embeds", prompt[None])
        text_embeds = select_output(outputs, "text_encoder", "text_embeds")
        error.add(expected[None], text_embeds[:, end])
    write_output_error(work, error)


def quantize_component(graph: Path, name: str, component_id: str, parameters: dict[str, Any]) -> Any:
    shapes = COMPONENT_GRAPHS[component_id]["inputs"]
    importer = onnx_source(str(graph), shape_dict=shapes, layout="NCHW", flexible_batch_size=True)
    loaded = load_model(importer, target=gen2_target)

    return loaded.quantize(
        calibration_data=None,
        quantization_config=quantization_config(parameters),
        model_name=name,
        log_level=compiler_log_level(),
    )


def compile_component(quantized: Any, build_dir: Path, component_id: str) -> Path:
    build_dir.mkdir(parents=True, exist_ok=False)
    quantized.compile(
        output_path=str(build_dir),
        log_level=compiler_log_level(),
        # Keep FP32 LayerNorm intermediates in both BF16-activation profiles.
        layer_norm_use_fp32_intermediates=True,
    )

    archive = find_one_mpk(build_dir)
    audit_mpk(archive, component_id)

    return archive


def execute(model: Any, input_name: str, value: np.ndarray) -> dict[tuple[int, ...], np.ndarray]:
    """Run a quantized encoder on one sample and return its outputs keyed by their distinct shapes."""
    outputs = model.execute(inputs={InputName(input_name): afe_layout(value)}, use_jax=True)

    return {np.asarray(output).shape: np.asarray(output) for output in outputs}


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    # The compiler's imports already give the root logger a handler, which a plain basicConfig would keep.
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    # Keyed by declared name: a resolved path may be a content-addressed file without it.
    converted = dict(zip(conversion_outputs(MODEL_DIR), arguments.models, strict=True))

    outputs = compile_model(converted, arguments.build_profile, arguments.fidelity_dataset, arguments.output_dir)
    for component_id, archive in outputs.items():
        print(f"Compiled {component_id} MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
