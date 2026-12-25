#!/usr/bin/env python3
"""Compile YOLOE-26-seg's converted text encoder, visual prompt encoder and detector into Modalix MPKs.

See docs/getting-started.md for environment setup and compile commands, and "Prepare a local build for inference" in
docs/local-development.md to assemble the package.
"""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from calibration import COCO_PROMPTS, normalize_prompts, prepare_calibration_data, tokenize
from model_registry.model import conversion_outputs
from model_utils.compile import compiler_log_level, find_one_mpk, parse_arguments, temporary_build_dir
from quantize import apply_mixed_precision, quantization_config, require_mixed_precision
from surgery import EMBEDDING, token_lookup
from utils.compile_helpers import (
    COMPONENTS,
    annotated_precisions,
    audit_mpk,
    load_prompt_vectors,
    profile_parameters,
    prompt_cache,
    save_outputs,
    save_prompt_vectors,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = MODEL_DIR.name
# Its own level, because the Model Compiler can configure logging before main() does and hide INFO messages.
LOGGER = logging.getLogger(MODEL_ID)
LOGGER.setLevel(logging.INFO)


def compile_model(converted: dict[str, Path], output: Path, profile_id: str, dataset: Path | None = None) -> Path:
    """Compile every component from the conversion outputs, keyed by declared name, and return compile-outputs.json.

    model.yaml declares the graphs first, in component order, then the files the package ships in prompt_assets.
    """
    declared = list(converted.items())
    graphs = dict(zip(COMPONENTS, [path for _, path in declared[: len(COMPONENTS)]], strict=True))
    runtime_files = dict(declared[len(COMPONENTS) :])
    parameters = profile_parameters(MODEL_DIR, profile_id, graphs)
    if "calibration_samples" in parameters["detector"] and dataset is None:
        raise ValueError(f"{profile_id} requires --dataset: a dataset-registry archive or an equivalent directory")

    # Checks the profile's bf16_regions. The converted detector stays unmarked.
    marked_detector = apply_mixed_precision(onnx.load(graphs["detector"]), profile_id)
    marks = annotated_precisions(marked_detector)

    output.mkdir(parents=True, exist_ok=False)

    with temporary_build_dir() as build:
        if marks:
            # The detector compiles from a marked copy under its declared name, whatever the converted file is called.
            graphs["detector"] = build / "detector.onnx"
            onnx.save(marked_detector, graphs["detector"])

        def quantize(component: str, calibration_data: list[dict[Any, np.ndarray]] | None = None) -> Any:
            return load_graph(graphs[component]).quantize(
                calibration_data=calibration_data,
                quantization_config=quantization_config(parameters[component]),
                model_name=f"{MODEL_ID}_{profile_id}_{component}",
                log_level=compiler_log_level(),
            )

        text_encoder = quantize("text_encoder")
        calibration_data = None
        if "calibration_samples" in parameters["detector"]:
            tokenizer_json, token_table = runtime_files.values()
            prompt_vectors = encode_calibration_prompts(
                text_encoder, graphs["text_encoder"], tokenizer_json, token_table
            )
            samples = int(parameters["detector"]["calibration_samples"])
            feeds = prepare_calibration_data(dataset, samples, prompt_vectors)
            calibration_data = [{InputName(name): value for name, value in feed.items()} for feed in feeds]

        # LayerNorm intermediates stay FP32 in the BF16 text encoder, as YOLO-World compiles its CLIP text tower.
        text_encoder.compile(
            output_path=str(build / "text_encoder"),
            log_level=compiler_log_level(),
            layer_norm_use_fp32_intermediates=True,
        )
        # The visual prompt encoder needs no calibration: it is BF16 in every profile.
        quantize("visual_prompt_encoder").compile(
            output_path=str(build / "visual_prompt_encoder"), log_level=compiler_log_level()
        )

        quantized_detector = quantize("detector", calibration_data)
        if marks:
            require_mixed_precision(quantized_detector, marks)
        quantized_detector.compile(output_path=str(build / "detector"), log_level=compiler_log_level())

        archives = {component: find_one_mpk(build / component) for component in graphs}
        for component, archive in archives.items():
            audit_mpk(archive, component)

        return save_outputs(output, MODEL_ID, profile_id, graphs, archives, runtime_files)


def load_graph(graph: Path) -> Any:
    return load_model(onnx_source(str(graph), layout="NCHW", flexible_batch_size=False), target=gen2_target)


def encode_calibration_prompts(
    text_encoder: Any, text_graph: Path, tokenizer_json: Path, token_table: Path
) -> np.ndarray:
    """Return the BF16 class embedding of each COCO prompt, in order, running the text encoder only when none are
    cached."""
    table = np.load(token_table, allow_pickle=False)

    with prompt_cache(COCO_PROMPTS, text_graph, tokenizer_json, table) as cached:
        if cached.exists():
            return load_prompt_vectors(cached, len(COCO_PROMPTS))

        vectors = execute_text_encoder(text_encoder, tokenize(COCO_PROMPTS, tokenizer_json), table)
        prompt_vectors = normalize_prompts(vectors)
        save_prompt_vectors(cached, prompt_vectors)

    return prompt_vectors


def execute_text_encoder(text_encoder: Any, token_ids: Sequence[np.ndarray], table: np.ndarray) -> np.ndarray:
    """Run each prompt's token IDs through the BF16 simulator and return one class embedding per prompt."""
    import jax

    vectors = []
    with jax.default_matmul_precision("highest"):
        for row in token_ids:
            # The Model Compiler executes channels-last, so each NCHW input becomes NHWC.
            inputs = {InputName(name): value.transpose(0, 2, 3, 1) for name, value in token_lookup(row, table).items()}
            (result,) = text_encoder.execute(inputs=inputs, use_jax=True)
            # Copied, because the compiler may reuse an output's storage on the next execute.
            vectors.append(np.array(result, np.float32).reshape(EMBEDDING))
            LOGGER.info("Encoded %d of %d calibration prompts", len(vectors), len(token_ids))

    return np.stack(vectors)


def main():
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO)

    # Keyed by declared name: a resolved path may be a content-addressed file without it.
    converted = dict(zip(conversion_outputs(MODEL_DIR), arguments.models, strict=True))
    manifest = compile_model(converted, arguments.output_dir, arguments.build_profile, arguments.dataset)
    print(f"Compile outputs: {manifest}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
