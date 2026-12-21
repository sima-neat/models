"""Export SigLIP 2's image and text encoders from the pinned checkpoint with surgery.py, with the files the
application and the compile read beside them.

surgery.py adapts the model in PyTorch, exports both encoders and splits them into one graph each. This script
first checks the checkpoint's processor against the preprocessing compile.py uses, then compares each split graph
with upstream SigLIP 2 on seeded images and fixed prompts, and the text encoder with the committed runtime probe.
It writes upstream's tokenizer as it is, the token embedding table, and the 64 fidelity prompts. Every file is
written to a temporary directory beside --output-dir, and only once every check passed are the outputs
conversion.outputs in model.yaml declares moved into --output-dir.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/siglip2_vit_b_16 default build/siglip2_vit_b_16/onnx

It writes the five conversion outputs into build/siglip2_vit_b_16/onnx and prints the passed check with the path of the
first, build/siglip2_vit_b_16/onnx/image_encoder.onnx:

    PyTorch/ONNX check of both encoders and text-encoder probe check passed: <path>
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from model_utils.convert import fetch_source, parse_arguments
from surgery import load_siglip, prepare_model, prepare_prompts, seeded_pixel_values
from utils.convert_helpers import (
    compare_preprocessing,
    compare_with_checkpoint,
    publish_outputs,
    validate_text_check,
    write_application_files,
    write_fidelity_prompts,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
TEXT_CHECK = Path(__file__).with_name("text_encoder_check.npz")
# The checkpoint, configuration, processor and tokenizer files the conversion loads, opened at the checkpoint.
FILES = (
    "model.safetensors",
    "config.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
)
# The prompts whose pooled embeddings the comparison with upstream checks, and the accepted float tolerances.
COMPARED_PROMPTS = 4
RTOL, ATOL = 1e-3, 1e-3
PROBE_RTOL, PROBE_ATOL = 1e-4, 1e-4


def convert(source: Path, output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    siglip, processor = load_siglip(source)
    prompt_ids, prompt_embeds = prepare_prompts(siglip, processor.tokenizer)
    compare_preprocessing(processor)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        converted_dir = Path(temporary)
        graphs = prepare_model(source, converted_dir)
        compare_with_checkpoint(
            graphs,
            siglip,
            seeded_pixel_values(processor),
            prompt_ids,
            prompt_embeds,
            compared_prompts=COMPARED_PROMPTS,
            rtol=RTOL,
            atol=ATOL,
        )
        validate_text_check(graphs["text_encoder"], TEXT_CHECK, rtol=PROBE_RTOL, atol=PROBE_ATOL)

        # The fetched file set holds the checkpoint and its processor files side by side.
        write_application_files(source.parent, siglip, converted_dir)
        write_fidelity_prompts(prompt_embeds, converted_dir)
        publish_outputs(MODEL_DIR, converted_dir, output_dir)

    image_encoder_graph = output_dir / graphs["image_encoder"].name
    print(f"PyTorch/ONNX check of both encoders and text-encoder probe check passed: {image_encoder_graph}")


def validate_source(source: dict) -> None:
    files = {item["path"] for item in source.get("files", [])}
    if source.get("type") != "file_set" or source.get("entrypoint") != FILES[0] or files != set(FILES):
        raise ValueError(f"the source must be SigLIP 2 ViT-B/16's {', '.join(FILES)}, opened at {FILES[0]}")


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
