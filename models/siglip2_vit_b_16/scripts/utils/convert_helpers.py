"""Provide convert.py with SigLIP 2 ViT-B/16 checkpoint comparison, probe verification and output staging."""

from __future__ import annotations

import hashlib
import io
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from calibration import preprocess_image
from model_registry.conversion import conversion_outputs
from surgery import (
    PROMPTS_FILE,
    TEXT_CHECK_SHA256,
    TOKEN_EMBEDDINGS_FILE,
    TOKENIZER_FILE,
    seeded_images,
    seeded_pixel_values,
)


def compare_preprocessing(processor: Any) -> None:
    """Check the checkpoint's processor against the preprocessing compile.py uses for fidelity, on the seeded
    images."""
    for image, expected in zip(seeded_images(), seeded_pixel_values(processor).numpy(), strict=True):
        content = io.BytesIO()
        image.save(content, format="PNG")
        # Pillow and the processor's Torchvision backend can round bilinear samples by one RGB level.
        np.testing.assert_allclose(
            preprocess_image(content.getvalue()).transpose(2, 0, 1), expected, rtol=0, atol=2 / 255 + 1e-6
        )


def compare_with_checkpoint(
    graphs: dict[str, Path],
    siglip: Any,
    pixel_values: Any,
    prompt_ids: Any,
    prompt_embeds: Any,
    *,
    compared_prompts: int,
    rtol: float,
    atol: float,
) -> None:
    """Compare the split image encoder and the split text encoder with upstream SigLIP 2."""
    import onnxruntime as ort
    import torch

    image_encoder = ort.InferenceSession(str(graphs["image_encoder"]), providers=["CPUExecutionProvider"])
    text_encoder = ort.InferenceSession(str(graphs["text_encoder"]), providers=["CPUExecutionProvider"])

    with torch.inference_mode():
        expected_image = siglip.get_image_features(pixel_values=pixel_values)
        expected_image = getattr(expected_image, "pooler_output", expected_image).numpy()
        expected_text = _text_features(siglip, prompt_ids[:compared_prompts]).numpy()

    for index, image in enumerate(pixel_values):
        (image_embeds,) = image_encoder.run(["image_embeds"], {"pixel_values": image[None].numpy()})
        np.testing.assert_allclose(image_embeds[0], expected_image[index], rtol=rtol, atol=atol)

    for index in range(compared_prompts):
        (text_embeds,) = text_encoder.run(["text_embeds"], {"token_embeds": prompt_embeds[index : index + 1].numpy()})
        np.testing.assert_allclose(text_embeds[0], expected_text[index], rtol=rtol, atol=atol)


def _text_features(siglip: Any, input_ids: Any) -> Any:
    features = siglip.get_text_features(input_ids=input_ids)
    return getattr(features, "pooler_output", features)


def validate_text_check(text_encoder_graph: Path, check_file: Path, *, rtol: float, atol: float) -> None:
    """Keep the committed runtime probes aligned with the converted text encoder."""
    import onnxruntime as ort

    content = check_file.read_bytes()
    if hashlib.sha256(content).hexdigest() != TEXT_CHECK_SHA256:
        raise ValueError("text_encoder_check.npz checksum does not match the exported probe contract")

    session = ort.InferenceSession(str(text_encoder_graph), providers=["CPUExecutionProvider"])
    with np.load(io.BytesIO(content), allow_pickle=False) as saved:
        rows = dict(zip(saved["row_ids"].tolist(), saved["rows"]))
        for ids, expected in zip(saved["token_ids"], saved["text_embeds"], strict=True):
            embeddings = np.stack([rows[token] for token in ids.tolist()])[None]
            (actual,) = session.run(["text_embeds"], {"token_embeds": embeddings})
            np.testing.assert_allclose(actual[0], expected, rtol=rtol, atol=atol)


def write_application_files(checkpoint_dir: Path, siglip: Any, converted_dir: Path) -> None:
    """Write upstream's tokenizer as it is and the FP32 token embedding table the CPU looks tokens up in."""
    shutil.copyfile(checkpoint_dir / TOKENIZER_FILE, converted_dir / TOKENIZER_FILE)
    table = siglip.text_model.embeddings.token_embedding.weight.detach().numpy()
    np.save(converted_dir / TOKEN_EMBEDDINGS_FILE, table, allow_pickle=False)


def write_fidelity_prompts(prompt_embeds: Any, converted_dir: Path) -> None:
    """Write the fidelity prompts' token embeddings."""
    np.savez(converted_dir / PROMPTS_FILE, prompts=prompt_embeds.numpy())


def publish_outputs(model_dir: Path, converted_dir: Path, output_dir: Path) -> None:
    """Move every declared conversion output into a new output_dir."""
    names = conversion_outputs(model_dir)
    missing = [name for name in names if not (converted_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"the conversion did not write {', '.join(missing)} in {converted_dir}")

    output_dir.mkdir()
    for name in names:
        (converted_dir / name).rename(output_dir / name)
