#!/usr/bin/env python3
r"""Compile the converted YOLO-World S graphs into two Modalix MPKs: a BF16 CLIP text encoder and a mostly INT8 image
detector.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on every file step 4 wrote. $calibration is the coco-2017-cal archive from step 3, or a
directory with at least 20 .jpg, .jpeg or .webp images in a cal2017/ folder.

    python models/yolo_world_s/scripts/compile.py \
        --model build/yolo_world_s/onnx/text_encoder.onnx \
        --model build/yolo_world_s/onnx/detector.onnx \
        --model build/yolo_world_s/onnx/text_calibration.onnx \
        --model build/yolo_world_s/onnx/tokenizer.json \
        --model build/yolo_world_s/onnx/token_embedding_table.npy \
        --build-profile w16a16_w8a8_mixed \
        --dataset "$calibration" \
        --output-dir build/yolo_world_s/w16a16_w8a8_mixed

The text encoder needs no calibration. The detector calibrates on 20 cal2017 images drawn with a fixed seed, each paired
with all 80 COCO prompts, and compiles from a copy marked with the profile's BF16 region; the run fails if a marked
operation lost its precision, or if an MPK leaves one MLA segment or its converted graph's float32 inputs and outputs.
The model declares no numerical fidelity, so the run draws no fidelity images. It writes,
under build/yolo_world_s/w16a16_w8a8_mixed:

    text_encoder/yolo_world_s_w16a16_w8a8_mixed_text_encoder_mpk.tar.gz
    detector/yolo_world_s_w16a16_w8a8_mixed_detector_mpk.tar.gz
    prompt_assets/token_embedding_table.npy
    prompt_assets/tokenizer.json
    compile-outputs.json

It also caches the 80 prompt embeddings as a .npy file under $YOLO_WORLD_PROMPT_CACHE, or ~/.cache/yolo-world/prompts
when that is unset. Prepare a local build for inference in docs/local-development.md lays these files out as the package
inference.py reads. The benchmarks take each MPK as an --mpk. Use a new --output-dir for each build.
"""

import logging
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.configs import QuantizationPrecision
from afe.load.importers.general_importer import onnx_source
from calibration import COCO_PROMPTS, normalize_prompts, prepare_calibration_data, prompt_batches
from model_registry.model import conversion_outputs
from model_utils.compile import (
    compiler_log_level,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from quantize import apply_mixed_precision, quantization_config
from surgery import (
    CALIBRATION_PROMPT_ROWS,
    COMPONENTS,
    DETECTOR_GRAPH,
    TEXT_CALIBRATION_GRAPH,
    TEXT_ENCODER_GRAPH,
    TOKEN_TABLE_FILE,
    TOKENIZER_FILE,
)
from utils.compile_helpers import (
    annotated_precisions,
    audit_mpk,
    load_prompt_vectors,
    profile_parameters,
    prompt_cache,
    save_outputs,
    save_prompt_vectors,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "yolo_world_s"


def compile_model(converted, output, profile_id, dataset=None):
    """Compile each component from the conversion outputs, keyed by file name, and return compile-outputs.json."""
    parameters = profile_parameters(MODEL_DIR, profile_id)
    text, detector = parameters["text_encoder"], parameters["detector"]

    # Checks the profile's bf16_regions. The converted detector stays unmarked.
    marked_detector = apply_mixed_precision(onnx.load(converted[DETECTOR_GRAPH]), profile_id)
    marks = {"detector": annotated_precisions(marked_detector)}

    if "calibration_samples" in detector and dataset is None:
        raise ValueError("the detector requires --dataset: a dataset-registry archive or an equivalent directory")

    output.mkdir(parents=True, exist_ok=False)

    with temporary_build_dir() as build:
        graphs = {"text_encoder": converted[TEXT_ENCODER_GRAPH], "detector": converted[DETECTOR_GRAPH]}
        if detector.get("bf16_regions"):
            # The detector compiles from a marked copy under its declared name, whatever the converted file is called.
            graphs["detector"] = build / DETECTOR_GRAPH
            onnx.save(marked_detector, graphs["detector"])

        archives = {}
        for component in COMPONENTS:
            loaded = load_graph(graphs[component])

            calibration_data = None
            if "calibration_samples" in parameters[component]:
                prompt_vectors = encode_calibration_prompts(converted, text)
                sample_count = int(parameters[component]["calibration_samples"])
                feeds = prepare_calibration_data(dataset, sample_count, prompt_vectors)
                calibration_data = [{InputName(name): value for name, value in feed.items()} for feed in feeds]

            quantized = loaded.quantize(
                calibration_data=calibration_data,
                quantization_config=quantization_config(parameters[component]),
                model_name=f"{MODEL_ID}_{profile_id}_{component}",
                log_level=compiler_log_level(),
            )
            if marks.get(component):
                require_mixed_precision(quantized, marks[component])

            quantized.compile(
                output_path=str(build / component),
                log_level=compiler_log_level(),
                layer_norm_use_fp32_intermediates=True,
            )

            archives[component] = find_one_mpk(build / component)
            audit_mpk(archives[component], component)

        return save_outputs(output, MODEL_ID, profile_id, graphs, archives, converted)


def load_graph(graph: Path) -> Any:
    return load_model(onnx_source(str(graph), layout="NCHW", flexible_batch_size=False), target=gen2_target)


def encode_calibration_prompts(
    converted: dict[str, Path], parameters: dict[str, Any], cache_dir: Path | None = None
) -> np.ndarray:
    """Return the BF16 unit vector of each COCO prompt, in order, running the text encoder only when none are cached."""
    graph, tokenizer_json = converted[TEXT_CALIBRATION_GRAPH], converted[TOKENIZER_FILE]
    table = np.load(converted[TOKEN_TABLE_FILE], allow_pickle=False)

    with prompt_cache(COCO_PROMPTS, graph, tokenizer_json, table, cache_dir) as cached:
        if cached.exists():
            return load_prompt_vectors(cached, len(COCO_PROMPTS))

        # The quantized BF16 text graph that encodes the calibration prompts in rows.
        encoder = load_graph(graph).quantize(
            calibration_data=None,
            quantization_config=quantization_config(parameters),
            model_name="yolo_world_text_calibration",
            log_level=compiler_log_level(),
        )
        vectors = execute_text_encoder(encoder, prompt_batches(COCO_PROMPTS, tokenizer_json, table))
        prompt_vectors = normalize_prompts(vectors)
        save_prompt_vectors(cached, prompt_vectors)

    return prompt_vectors


def execute_text_encoder(encoder: Any, batches: Iterable[tuple[int, dict[str, np.ndarray]]]) -> np.ndarray:
    """Run each batch of prompt rows through the BF16 simulator and return one vector per prompt."""
    import jax

    vectors = []
    with jax.default_matmul_precision("highest"):
        for count, batch in batches:
            inputs = {InputName(name): value for name, value in batch.items()}
            (result,) = encoder.execute(inputs=inputs, use_jax=True)
            # Copied, because the compiler may reuse an output's storage on the next execute.
            rows = np.array(result, np.float32).reshape(CALIBRATION_PROMPT_ROWS, 512)
            vectors.append(rows[:count])
            logging.info("Encoded %d calibration prompts", sum(map(len, vectors)))

    return np.concatenate(vectors)


def require_mixed_precision(quantized: Any, marks: dict[str, str]) -> None:
    """Fail when AFE quantized a marked detector operation at another precision, or matched no BF16 mark at all.

    Each AFE operation is matched to the marks of the source operations it names. An operation AFE fused from
    sources on both sides of a region boundary must take one of their precisions; one with sources on one side must
    take that side's precision.
    """
    matched, mismatches = Counter(), []
    for node in quantized._net.iter_nodes_recursive():
        config = getattr(node.ir, "quant_config", None)
        if config is None or config.quantization_precision.value is None:
            continue

        marked = {QuantizationPrecision(marks[name]) for name in node.source_node_names or () if name in marks}
        if not marked:
            continue

        precision = config.quantization_precision.value
        if precision in marked:
            matched[precision.value] += 1
            continue
        mismatches.append(
            f"{node.name} ({type(node.ir.operation).__name__}): {getattr(precision, 'value', '-')}, "
            f"expected {sorted(item.value for item in marked)} from {node.source_node_names}"
        )

    if mismatches:
        raise RuntimeError("Detector operations did not quantize at their marked precision:\n" + "\n".join(mismatches))

    # A region no AFE operation names would otherwise pass unchecked.
    if not matched[QuantizationPrecision.BFLOAT_16.value]:
        raise RuntimeError(f"no quantized detector operation came from a BF16-marked source operation: {dict(matched)}")

    logging.info("Quantized detector operations matched to marks: %s", dict(matched))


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
