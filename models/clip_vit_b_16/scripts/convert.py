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

import shutil
import tempfile
from pathlib import Path

import numpy as np
from model_registry.conversion import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from surgery import (
    PROMPTS_FILE,
    TOKEN_EMBEDDINGS_FILE,
    TOKENIZER_FILE,
    load_clip,
    prepare_model,
    prepare_prompts,
    seeded_pixel_values,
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
# The prompts whose end-of-text rows the comparison with upstream checks.
COMPARED_PROMPTS = 4


def convert(source, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    clip, processor = load_clip(source)
    prompt_ids, prompt_embeds = prepare_prompts(clip, processor.tokenizer)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        converted_dir = Path(temporary)
        graphs = prepare_model(source, converted_dir)
        compare_with_checkpoint(graphs, clip, seeded_pixel_values(processor), prompt_ids, prompt_embeds)
        # The fetched file set holds the checkpoint and its processor files side by side.
        write_application_files(source.parent, clip, converted_dir)
        write_fidelity_prompts(prompt_ids, prompt_embeds, converted_dir)
        publish_outputs(converted_dir, output_dir)
    image_encoder_graph = output_dir / graphs["image_encoder"].name
    print(f"PyTorch/ONNX check of both encoders passed: {image_encoder_graph}")


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


def text_features(clip, input_ids):
    features = clip.get_text_features(input_ids=input_ids)
    return getattr(features, "pooler_output", features)


def compare_with_checkpoint(graphs, clip, pixel_values, prompt_ids, prompt_embeds):
    """Compare the split image encoder and the split text encoder's end-of-text rows with upstream CLIP."""
    import onnxruntime as ort
    import torch

    # The end-of-text token has the highest id in CLIP's vocabulary.
    prompt_ends = prompt_ids.argmax(-1)
    image_encoder = ort.InferenceSession(str(graphs["image_encoder"]), providers=["CPUExecutionProvider"])
    text_encoder = ort.InferenceSession(str(graphs["text_encoder"]), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected_image = clip.get_image_features(pixel_values=pixel_values)
        expected_image = getattr(expected_image, "pooler_output", expected_image).numpy()
        expected_text = text_features(clip, prompt_ids[:COMPARED_PROMPTS]).numpy()
    for index, image in enumerate(pixel_values):
        (image_embeds,) = image_encoder.run(["image_embeds"], {"pixel_values": image[None].numpy()})
        np.testing.assert_allclose(image_embeds[0], expected_image[index], rtol=1e-3, atol=1e-3)
    for index in range(COMPARED_PROMPTS):
        (text_embeds,) = text_encoder.run(["text_embeds"], {"token_embeds": prompt_embeds[index : index + 1].numpy()})
        np.testing.assert_allclose(text_embeds[0, int(prompt_ends[index])], expected_text[index], rtol=1e-3, atol=1e-3)


def write_application_files(checkpoint_dir, clip, converted_dir):
    """Write upstream's tokenizer as it is and the FP32 token embedding table the CPU looks tokens up in."""
    shutil.copyfile(checkpoint_dir / TOKENIZER_FILE, converted_dir / TOKENIZER_FILE)
    table = clip.text_model.embeddings.token_embedding.weight.detach().numpy()
    np.save(converted_dir / TOKEN_EMBEDDINGS_FILE, table, allow_pickle=False)


def write_fidelity_prompts(prompt_ids, prompt_embeds, converted_dir):
    """Write the fidelity prompts' token embeddings and the position of each one's end-of-text token."""
    np.savez(converted_dir / PROMPTS_FILE, prompts=prompt_embeds.numpy(), ends=prompt_ids.argmax(-1).numpy())


def publish_outputs(converted_dir, output_dir):
    """Move every declared conversion output into a new output_dir."""
    names = conversion_outputs(MODEL_DIR)
    missing = [name for name in names if not (converted_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"the conversion did not write {', '.join(missing)} in {converted_dir}")
    output_dir.mkdir()
    for name in names:
        (converted_dir / name).rename(output_dir / name)


def validate_source(source):
    files = {item["path"] for item in source.get("files", [])}
    if source.get("type") != "file_set" or source.get("entrypoint") != FILES[0] or files != set(FILES):
        raise ValueError(f"the source must be CLIP ViT-B/16's {', '.join(FILES)}, opened at {FILES[0]}")


if __name__ == "__main__":
    main()
