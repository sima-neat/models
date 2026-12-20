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

import hashlib
import io
import shutil
import tempfile
from pathlib import Path

import numpy as np
from calibration import preprocess_image
from model_registry.conversion import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from surgery import (
    PROMPTS_FILE,
    TEXT_CHECK_SHA256,
    TOKEN_EMBEDDINGS_FILE,
    TOKENIZER_FILE,
    load_siglip,
    prepare_model,
    prepare_prompts,
    seeded_images,
    seeded_pixel_values,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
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
# The prompts whose pooled embeddings the comparison with upstream checks.
COMPARED_PROMPTS = 4


def convert(source, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    siglip, processor = load_siglip(source)
    prompt_ids, prompt_embeds = prepare_prompts(siglip, processor.tokenizer)
    compare_preprocessing(processor)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        converted_dir = Path(temporary)
        graphs = prepare_model(source, converted_dir)
        compare_with_checkpoint(graphs, siglip, seeded_pixel_values(processor), prompt_ids, prompt_embeds)
        validate_text_check(graphs["text_encoder"])
        # The fetched file set holds the checkpoint and its processor files side by side.
        write_application_files(source.parent, siglip, converted_dir)
        write_fidelity_prompts(prompt_embeds, converted_dir)
        publish_outputs(converted_dir, output_dir)
    image_encoder_graph = output_dir / graphs["image_encoder"].name
    print(f"PyTorch/ONNX check of both encoders and text-encoder probe check passed: {image_encoder_graph}")


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


def text_features(siglip, input_ids):
    features = siglip.get_text_features(input_ids=input_ids)
    return getattr(features, "pooler_output", features)


def compare_preprocessing(processor):
    """Check the checkpoint's processor against the preprocessing compile.py uses for fidelity, on the seeded
    images."""
    for image, expected in zip(seeded_images(), seeded_pixel_values(processor).numpy(), strict=True):
        content = io.BytesIO()
        image.save(content, format="PNG")
        # Pillow and the processor's Torchvision backend can round bilinear samples by one RGB level.
        np.testing.assert_allclose(
            preprocess_image(content.getvalue()).transpose(2, 0, 1), expected, rtol=0, atol=2 / 255 + 1e-6
        )


def compare_with_checkpoint(graphs, siglip, pixel_values, prompt_ids, prompt_embeds):
    """Compare the split image encoder and the split text encoder with upstream SigLIP 2."""
    import onnxruntime as ort
    import torch

    image_encoder = ort.InferenceSession(str(graphs["image_encoder"]), providers=["CPUExecutionProvider"])
    text_encoder = ort.InferenceSession(str(graphs["text_encoder"]), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected_image = siglip.get_image_features(pixel_values=pixel_values)
        expected_image = getattr(expected_image, "pooler_output", expected_image).numpy()
        expected_text = text_features(siglip, prompt_ids[:COMPARED_PROMPTS]).numpy()
    for index, image in enumerate(pixel_values):
        (image_embeds,) = image_encoder.run(["image_embeds"], {"pixel_values": image[None].numpy()})
        np.testing.assert_allclose(image_embeds[0], expected_image[index], rtol=1e-3, atol=1e-3)
    for index in range(COMPARED_PROMPTS):
        (text_embeds,) = text_encoder.run(["text_embeds"], {"token_embeds": prompt_embeds[index : index + 1].numpy()})
        np.testing.assert_allclose(text_embeds[0], expected_text[index], rtol=1e-3, atol=1e-3)


def validate_text_check(text_encoder_graph):
    """Keep the committed runtime probes aligned with the converted text encoder."""
    import onnxruntime as ort

    content = Path(__file__).with_name("text_encoder_check.npz").read_bytes()
    if hashlib.sha256(content).hexdigest() != TEXT_CHECK_SHA256:
        raise ValueError("text_encoder_check.npz checksum does not match the exported probe contract")
    session = ort.InferenceSession(str(text_encoder_graph), providers=["CPUExecutionProvider"])
    with np.load(io.BytesIO(content), allow_pickle=False) as saved:
        rows = dict(zip(saved["row_ids"].tolist(), saved["rows"]))
        for ids, expected in zip(saved["token_ids"], saved["text_embeds"], strict=True):
            embeddings = np.stack([rows[token] for token in ids.tolist()])[None]
            (actual,) = session.run(["text_embeds"], {"token_embeds": embeddings})
            np.testing.assert_allclose(actual[0], expected, rtol=1e-4, atol=1e-4)


def write_application_files(checkpoint_dir, siglip, converted_dir):
    """Write upstream's tokenizer as it is and the FP32 token embedding table the CPU looks tokens up in."""
    shutil.copyfile(checkpoint_dir / TOKENIZER_FILE, converted_dir / TOKENIZER_FILE)
    table = siglip.text_model.embeddings.token_embedding.weight.detach().numpy()
    np.save(converted_dir / TOKEN_EMBEDDINGS_FILE, table, allow_pickle=False)


def write_fidelity_prompts(prompt_embeds, converted_dir):
    """Write the fidelity prompts' token embeddings."""
    np.savez(converted_dir / PROMPTS_FILE, prompts=prompt_embeds.numpy())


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
        raise ValueError(f"the source must be SigLIP 2 ViT-B/16's {', '.join(FILES)}, opened at {FILES[0]}")


if __name__ == "__main__":
    main()
