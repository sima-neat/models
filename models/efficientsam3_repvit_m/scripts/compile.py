#!/usr/bin/env python3
"""Compile EfficientSAM3 RepViT-M's text encoder and image model into Modalix MPKs and measure their fidelity.

See docs/getting-started.md for compile setup and docs/local-development.md to assemble a local build.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from calibration import fidelity_samples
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
from prompt_inputs import one_hot, pack_text, tokenize
from quantize import quantization_config
from surgery import COMPONENTS, GRAPHS, INPUTS, OUTPUTS, TOKENIZER_FILE
from utils.compile_helpers import compare_with_onnx, component_name, load_outputs, save_build, save_outputs

MODEL_DIR = Path(__file__).resolve().parents[1]


def compile_model(
    converted: dict[str, Path], profile_id: str, fidelity_dataset: Path, output_dir: Path
) -> dict[str, Path]:
    """Compile both components and measure the pipeline's fidelity, from the conversion outputs keyed by file name."""
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    graphs = {component: converted[GRAPHS[component]] for component in COMPONENTS}
    inputs = {"profile_id": profile_id, "tokenizer": converted[TOKENIZER_FILE], "dataset": fidelity_dataset}

    with temporary_build_dir() as work:
        # One process per component, because the compiler keeps its memory until its process ends.
        run_in_subprocess(compile_text_encoder, graph=graphs["text_encoder"], work=work, **inputs)
        run_in_subprocess(compile_image_model, graph=graphs["image_model"], work=work, **inputs)
        run_in_subprocess(compare_with_onnx, model_dir=MODEL_DIR, graphs=graphs, work=work, **inputs)

        return save_build(work, output_dir, MODEL_DIR.name, profile_id, graphs, converted[TOKENIZER_FILE])


def compile_text_encoder(graph: Path, profile_id: str, tokenizer: Path, dataset: Path, work: Path) -> None:
    encoder = compile_component("text_encoder", graph, profile_id, work)

    features = []
    for _, prompt in select_fidelity_samples(dataset):
        token_rows = one_hot(tokenize(prompt, tokenizer))
        (output,) = encoder.execute(inputs={InputName("token_one_hot"): token_rows}, use_jax=True)
        features.append({"text_features": output})
    save_outputs(work, "text_encoder", features)


def compile_image_model(graph: Path, profile_id: str, tokenizer: Path, dataset: Path, work: Path) -> None:
    model = compile_component("image_model", graph, profile_id, work)

    # The image model reads the quantized encoder's features, as on the board.
    predictions = []
    encoded = load_outputs(work, "text_encoder")
    for (pixels, prompt), features in zip(select_fidelity_samples(dataset), encoded, strict=True):
        text = pack_text(features["text_features"], tokenize(prompt, tokenizer))
        outputs = model.execute(inputs={InputName("pixel_values"): pixels, InputName("text"): text}, use_jax=True)
        predictions.append(dict(zip(OUTPUTS["image_model"], outputs, strict=True)))
    save_outputs(work, "image_model", predictions)


def select_fidelity_samples(dataset: Path) -> list[tuple[np.ndarray, str]]:
    return fidelity_samples(dataset, load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"])


def compile_component(component: str, graph: Path, profile_id: str, work: Path) -> Any:
    """Quantize, compile and audit one component, and return its quantized model."""
    importer = onnx_source(str(graph), shape_dict=INPUTS[component], layout="NCHW", flexible_batch_size=False)
    loaded = load_model(importer, target=gen2_target)

    name = component_name(MODEL_DIR.name, profile_id, component)
    quantized = loaded.quantize(
        calibration_data=None,
        quantization_config=quantization_config(component_parameters(MODEL_DIR, profile_id, component)),
        model_name=name,
        log_level=compiler_log_level(),
    )

    # Every MLA simulator thread needs memory, and the simulator starts one per CPU unless this sets another count.
    os.environ.setdefault("SIMA_MLA_SIM_PARALLEL", "1")
    quantized.compile(
        output_path=str(work / name),
        log_level=compiler_log_level(),
        # BF16 LayerNorm intermediates lose precision over the text encoder's 49 and the image model's 58 norms.
        layer_norm_use_fp32_intermediates=True,
    )

    # One output ends in its float32 cast. Two are gathered by a pass-through.
    kernel = "cast_transform" if len(OUTPUTS[component]) == 1 else "pass_through"
    audit_float32_single_mla_mpk(
        find_one_mpk(work / name), INPUTS[component], list(OUTPUTS[component].values()), output_kernel=kernel
    )

    return quantized


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    # The compiler's imports already give the root logger a handler, which a plain basicConfig would keep.
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    # Keyed by declared name: a resolved path may be a content-addressed file without it.
    converted = dict(zip([*GRAPHS.values(), TOKENIZER_FILE], arguments.models, strict=True))

    archives = compile_model(converted, arguments.build_profile, arguments.fidelity_dataset, arguments.output_dir)
    for component, archive in archives.items():
        print(f"Compiled {component} MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
