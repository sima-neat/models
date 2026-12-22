"""Export Cohere Transcribe 2.0 Nano and compare both graphs and log-mel features with the pinned checkpoint.

See docs/getting-started.md for setup and commands.
"""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from model_registry.model import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from surgery import FRONTEND_FILE, PROCESSOR_FILE, TOKENIZER_FILE, checkpoint_sizes, prepare_model
from utils.convert_helpers import compare_with_reference, frontend_arrays, log_mel

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "model.safetensors"
# The upstream tokenizer, processor and model load these files beside the checkpoint.
ASSETS = ("config.json", "generation_config.json", PROCESSOR_FILE, TOKENIZER_FILE, "tokenizer_config.json")
SEEDS = range(440, 443)
# Samples of each seeded check recording: 3 s at 16 kHz.
CHECK_SAMPLES = 48_000
# Valid log-mel frames of each seeded reference clip: a full clip, a 10 s clip, and one that ends between two encoder
# rows. The clip itself always holds the processor's longest clip, as the compiled encoder does.
REFERENCE_VALID_FRAMES = (None, 1000, 995)
# The decoder prompt of the reference: English, verbatim, as processor_config.json's prompt_template fills it.
PROMPT_SLOTS = {"language": "en", "transcript_mode": "verbatim"}
# Seeded text tokens the reference decodes after the prompt.
REFERENCE_TEXT_TOKENS = 6
# Allow for FP32 rounding when folding the bridge and changing the order of the attention products.
ATOL, RTOL = 3e-3, 2e-4


def convert(source, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    names = conversion_outputs(MODEL_DIR)
    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        directory = Path(temporary)
        graphs = prepare_model(source, directory)
        state_error, logit_error = compare_outputs(source.parent, graphs)
        write_application_files(source.parent, directory)
        missing = [name for name in names if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(f"conversion did not write {', '.join(missing)} in {directory}")
        output_dir.mkdir()
        for name in names:
            (directory / name).rename(output_dir / name)
    print(
        f"Upstream and log-mel checks passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest cross-attention state difference {state_error:.2e} and logit difference {logit_error:.2e}: "
        f"{output_dir / names[0]}"
    )


def validate_source(source):
    declared = (source.get("entrypoint"), sorted(item["path"] for item in source.get("files", [])))
    expected = (CHECKPOINT, sorted((CHECKPOINT, *ASSETS)))
    if declared != expected:
        raise ValueError(f"Expected the checkpoint and files {expected}, model.yaml declares {declared}")


def compare_outputs(checkpoint_dir, graphs):
    """Run the original model independently of the rewrite, releasing its weights before loading the ONNX graphs."""
    import torch
    from transformers import AutoTokenizer, CohereAsrV2ForConditionalGeneration

    processor = json.loads((checkpoint_dir / PROCESSOR_FILE).read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(
        checkpoint_dir, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    reference = reference_outputs(model, tokenizer, processor, processor["feature_extractor"]["feature_size"])
    del model
    _, clip, steps = checkpoint_sizes(checkpoint_dir)
    return compare_with_reference(graphs, reference, clip, steps, atol=ATOL, rtol=RTOL)


def reference_outputs(model, tokenizer, processor, mel_bins):
    """Compute each layer's keys and values for all clips and the next-token logits on the 10 s clip."""
    import torch

    extractor = processor["feature_extractor"]
    clip_frames = int(extractor["max_audio_clip_s"] * extractor["sampling_rate"]) // extractor["hop_length"]
    valid_frames = [clip_frames if valid is None else valid for valid in REFERENCE_VALID_FRAMES]
    features = torch.zeros(len(SEEDS), clip_frames, mel_bins)
    for index, (seed, valid) in enumerate(zip(SEEDS, valid_frames, strict=True)):
        features[index, :valid] = torch.from_numpy(np.random.default_rng(seed).normal(size=(valid, mel_bins)))
    masks = (torch.arange(clip_frames)[None] < torch.tensor(valid_frames)[:, None]).long()

    rng = np.random.default_rng(SEEDS.start)
    # Any token IDs exercise the decoder, because the check compares logits, not text.
    text = rng.integers(0, len(tokenizer), size=REFERENCE_TEXT_TOKENS).tolist()
    tokens = torch.tensor([prompt_tokens(tokenizer, processor) + text])
    decoder_clip = 1
    with torch.inference_mode():
        encoded = model.model.encoder(features, attention_mask=masks).last_hidden_state
        projected = model.model.multi_modal_projector(encoded)
        states = []
        for layer in model.model.decoder.layers:
            attention = layer.encoder_attn
            keys = attention.k_proj(projected).unflatten(-1, (-1, attention.head_dim))
            states += [attention.k_norm(keys).flatten(-2), attention.v_proj(projected)]
        logits = model(
            encoder_outputs=(encoded[decoder_clip : decoder_clip + 1],),
            attention_mask=masks[decoder_clip : decoder_clip + 1],
            decoder_input_ids=tokens,
        ).logits
    return {
        "features": features,
        "valid_frames": valid_frames,
        "cross_states": torch.cat(states, dim=-1),
        "decoder_clip": decoder_clip,
        "tokens": tokens[0],
        "logits": logits[0],
    }


def prompt_tokens(tokenizer, processor):
    """The decoder prompt processor_config.json's prompt_template gives for PROMPT_SLOTS, as token IDs."""
    return [tokenizer.convert_tokens_to_ids(item.format(**PROMPT_SLOTS)) for item in processor["prompt_template"]]


def write_application_files(checkpoint_dir, directory):
    """Copy the upstream text assets byte for byte and check the frontend arrays as saved."""
    import torch
    from transformers import CohereAsrFeatureExtractor

    for name in (TOKENIZER_FILE, PROCESSOR_FILE):
        shutil.copyfile(checkpoint_dir / name, directory / name)
    extractor = CohereAsrFeatureExtractor.from_pretrained(checkpoint_dir, local_files_only=True)
    arrays = frontend_arrays(extractor)
    np.savez(directory / FRONTEND_FILE, **{name: array.numpy() for name, array in arrays.items()})
    with np.load(directory / FRONTEND_FILE) as saved:
        compare_frontend({name: torch.from_numpy(saved[name]) for name in saved.files}, extractor)


def compare_frontend(frontend, extractor):
    """Check that the saved arrays reproduce the upstream feature extractor on seeded recordings."""
    for seed in SEEDS:
        audio = np.random.default_rng(seed).uniform(-0.5, 0.5, CHECK_SAMPLES).astype(np.float32)
        expected = extractor(audio, sampling_rate=extractor.sampling_rate, return_tensors="np")["input_features"][0]
        actual = log_mel(audio, frontend, extractor)
        # The extractor masks its extra frame as padding. The tolerance covers its dither, which the FP32
        # baseline and the deployed frontend both omit.
        np.testing.assert_allclose(actual, expected[: len(actual)], rtol=1e-3, atol=1e-3, equal_nan=False)


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
