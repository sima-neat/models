"""Export CLIP ViT-B/16's image and text encoders from the pinned checkpoint with surgery.py, with the files the
application and the compile read beside them.

surgery.py rewrites the image encoder in PyTorch, exports both encoders and splits them into one graph each. This
script then compares each split graph with upstream CLIP on seeded images and fixed prompts. It writes upstream's
tokenizer as it is, the token embedding table, and the 64 fidelity prompts. Every file is written to a temporary
directory beside --output-dir, and only once every check passed are the outputs conversion.outputs in model.yaml
declares moved into --output-dir.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/clip_vit_b_16 default build/clip_vit_b_16/onnx

It writes the five conversion outputs into build/clip_vit_b_16/onnx and prints the passed check with the path of the
first, build/clip_vit_b_16/onnx/image_encoder.onnx:

    PyTorch/ONNX check of both encoders passed: <path>
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from model_utils.convert import fetch_source, parse_arguments
from surgery import load_clip, prepare_model, prepare_prompts, seeded_pixel_values
from utils.convert_helpers import (
    compare_with_checkpoint,
    publish_outputs,
    write_application_files,
    write_fidelity_prompts,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
# The checkpoint, configuration, processor and tokenizer files the conversion loads, opened at the checkpoint.
FILES = (
    "pytorch_model.bin",
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
)
# The prompts whose end-of-text rows the comparison with upstream checks, and the accepted float tolerance.
COMPARED_PROMPTS = 4
RTOL, ATOL = 1e-3, 1e-3


def convert(source: Path, output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    clip, processor = load_clip(source)
    prompt_ids, prompt_embeds = prepare_prompts(clip, processor.tokenizer)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        converted_dir = Path(temporary)
        graphs = prepare_model(source, converted_dir)
        compare_with_checkpoint(
            graphs,
            clip,
            seeded_pixel_values(processor),
            prompt_ids,
            prompt_embeds,
            compared_prompts=COMPARED_PROMPTS,
            rtol=RTOL,
            atol=ATOL,
        )

        # The fetched file set holds the checkpoint and its processor files side by side.
        write_application_files(source.parent, clip, converted_dir)
        write_fidelity_prompts(prompt_ids, prompt_embeds, converted_dir)
        publish_outputs(MODEL_DIR, converted_dir, output_dir)

    image_encoder_graph = output_dir / graphs["image_encoder"].name
    print(f"PyTorch/ONNX check of both encoders passed: {image_encoder_graph}")


def validate_source(source: dict) -> None:
    files = {item["path"] for item in source.get("files", [])}
    if source.get("type") != "file_set" or source.get("entrypoint") != FILES[0] or files != set(FILES):
        raise ValueError(f"the source must be CLIP ViT-B/16's {', '.join(FILES)}, opened at {FILES[0]}")


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
