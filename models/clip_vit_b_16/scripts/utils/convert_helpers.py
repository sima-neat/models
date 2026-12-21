"""Provide convert.py with CLIP ViT-B/16 checkpoint comparison and conversion output staging."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
from model_registry.conversion import conversion_outputs
from surgery import PROMPTS_FILE, TOKEN_EMBEDDINGS_FILE, TOKENIZER_FILE


def compare_with_checkpoint(
    graphs: dict[str, Path],
    clip: Any,
    pixel_values: Any,
    prompt_ids: Any,
    prompt_embeds: Any,
    *,
    compared_prompts: int,
    rtol: float,
    atol: float,
) -> None:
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
        expected_text = _text_features(clip, prompt_ids[:compared_prompts]).numpy()

    for index, image in enumerate(pixel_values):
        (image_embeds,) = image_encoder.run(["image_embeds"], {"pixel_values": image[None].numpy()})
        np.testing.assert_allclose(image_embeds[0], expected_image[index], rtol=rtol, atol=atol)

    for index in range(compared_prompts):
        (text_embeds,) = text_encoder.run(["text_embeds"], {"token_embeds": prompt_embeds[index : index + 1].numpy()})
        np.testing.assert_allclose(text_embeds[0, int(prompt_ends[index])], expected_text[index], rtol=rtol, atol=atol)


def _text_features(clip: Any, input_ids: Any) -> Any:
    features = clip.get_text_features(input_ids=input_ids)
    return getattr(features, "pooler_output", features)


def write_application_files(checkpoint_dir: Path, clip: Any, converted_dir: Path) -> None:
    """Write upstream's tokenizer as it is and the FP32 token embedding table the CPU looks tokens up in."""
    shutil.copyfile(checkpoint_dir / TOKENIZER_FILE, converted_dir / TOKENIZER_FILE)
    table = clip.text_model.embeddings.token_embedding.weight.detach().numpy()
    np.save(converted_dir / TOKEN_EMBEDDINGS_FILE, table, allow_pickle=False)


def write_fidelity_prompts(prompt_ids: Any, prompt_embeds: Any, converted_dir: Path) -> None:
    """Write the fidelity prompts' token embeddings and the position of each one's end-of-text token."""
    np.savez(converted_dir / PROMPTS_FILE, prompts=prompt_embeds.numpy(), ends=prompt_ids.argmax(-1).numpy())


def publish_outputs(model_dir: Path, converted_dir: Path, output_dir: Path) -> None:
    """Move every declared conversion output into a new output_dir."""
    names = conversion_outputs(model_dir)
    missing = [name for name in names if not (converted_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"the conversion did not write {', '.join(missing)} in {converted_dir}")

    output_dir.mkdir()
    for name in names:
        (converted_dir / name).rename(output_dir / name)
