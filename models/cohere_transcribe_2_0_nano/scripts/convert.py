"""Bundle the pinned Cohere Transcribe 2.0 Nano checkpoint with its processor files, its log-mel frontend arrays,
and the upstream model's outputs on seeded inputs, for surgery.py, with no graph change and no ONNX export.

surgery.py rebuilds the model in plain PyTorch at compile time, so the bundle holds every tensor and every processor
file unchanged. It adds the two arrays the upstream feature extractor computes at load time, its mel filters and its
analysis window, and what transformers' model computes on seeded inputs: the cross-attention keys and values the
encoder feeds the decoder, and the decoder's logits. The Model Compiler's transformers predates this model, so
surgery.py checks its graphs against these outputs in place of the model itself.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from model_registry.conversion import conversion_outputs
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "model.safetensors"
# The processor and model configuration surgery.py rebuilds the model from, kept as their original text.
ASSETS = ("config.json", "generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json")
BUNDLE_ENTRIES = {"state_dict", "assets", "frontend", "reference"}
SEEDS = range(440, 443)
# Samples of each seeded check recording: 3 s at 16 kHz.
CHECK_SAMPLES = 48000
# Valid log-mel frames of each seeded reference clip: a full clip, a 10 s clip, and one that ends between two encoder
# rows. The clip itself always holds the processor's longest clip, as the compiled encoder does.
REFERENCE_VALID_FRAMES = (None, 1000, 995)
# The decoder prompt of the reference: English, verbatim, as processor_config.json's prompt_template fills it.
PROMPT_SLOTS = {"language": "en", "transcript_mode": "verbatim"}
# Seeded text tokens the reference decodes after the prompt.
REFERENCE_TEXT_TOKENS = 6


def validate_source(source):
    declared = (source.get("entrypoint"), sorted(item["path"] for item in source.get("files", [])))
    expected = (CHECKPOINT, sorted((CHECKPOINT, *ASSETS)))
    if declared != expected:
        raise ValueError(f"Expected the checkpoint and files {expected}, model.yaml declares {declared}")


def frontend_arrays(extractor):
    """The mel filters and the analysis window the upstream feature extractor applies, as float32 tensors."""
    import torch

    return {
        "mel_filters": extractor.mel_filters.to(torch.float32).contiguous(),
        # The extractor builds this window inside each call and keeps no copy of it.
        "window": torch.hann_window(extractor.win_length, periodic=False, dtype=torch.float32),
    }


def log_mel(audio, frontend, extractor):
    """The extractor's normalized log-mel features of one recording, from the bundled arrays alone, without its
    dither."""
    filters, window = frontend["mel_filters"].numpy(), frontend["window"].numpy()
    emphasized = np.concatenate((audio[:1], audio[1:] - np.float32(extractor.preemphasis) * audio[:-1]))
    padded = np.pad(emphasized, extractor.n_fft // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, extractor.n_fft)[:: extractor.hop_length]
    spectrum = np.fft.rfft(frames * np.pad(window, (extractor.n_fft - extractor.win_length) // 2), axis=-1)
    features = np.log((np.abs(spectrum) ** 2) @ filters.T + 2.0**-24)[: len(audio) // extractor.hop_length]
    return (features - features.mean(axis=0)) / (features.std(axis=0, ddof=1) + 1e-5)


def compare_frontend(frontend, extractor):
    """Check that the bundled arrays reproduce the upstream feature extractor on seeded recordings."""
    for seed in SEEDS:
        audio = np.random.default_rng(seed).uniform(-0.5, 0.5, CHECK_SAMPLES).astype(np.float32)
        expected = extractor(audio, sampling_rate=extractor.sampling_rate, return_tensors="np")["input_features"][0]
        actual = log_mel(audio, frontend, extractor)
        # The extractor returns one more frame, which its attention mask marks as padding. Its dither adds noise
        # 50 dB below these recordings, which the tolerance covers.
        np.testing.assert_allclose(actual, expected[: len(actual)], rtol=1e-3, atol=1e-3)


def prompt_tokens(tokenizer, processor):
    """The decoder prompt processor_config.json's prompt_template gives for PROMPT_SLOTS, as token IDs."""
    return [tokenizer.convert_tokens_to_ids(item.format(**PROMPT_SLOTS)) for item in processor["prompt_template"]]


def reference_outputs(model, tokenizer, processor, mel_bins):
    """The upstream model's cross-attention keys and values and its decoder logits on seeded inputs.

    `cross_states` holds, for each decoder layer in order, the normalized cross-attention keys, then the values,
    of each encoder row: the tensor the compiled encoder returns. `logits` are the decoder's next-token logits
    after each token of `tokens`, a prompt and seeded text, over the encoder output of the 10 s clip.
    """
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
        "valid_frames": torch.tensor(valid_frames),
        "cross_states": torch.cat(states, dim=-1),
        "decoder_clip": torch.tensor(decoder_clip),
        "tokens": tokens[0],
        "logits": logits[0],
    }


def validate_bundle(path, tensors, assets):
    """Check that the written bundle loads without pickled code and holds every tensor and file unchanged."""
    import torch

    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if set(bundle) != BUNDLE_ENTRIES:
        raise ValueError(f"Unexpected bundle entries: {sorted(bundle)}")
    if bundle["assets"] != assets:
        raise ValueError("The bundle changed a processor or configuration file")
    if bundle["state_dict"].keys() != tensors.keys():
        raise ValueError("The bundle holds other tensors than the checkpoint")
    for name, tensor in tensors.items():
        saved = bundle["state_dict"][name]
        if saved.dtype != tensor.dtype or not torch.equal(saved, tensor):
            raise ValueError(f"The bundle changed the tensor {name}")


def convert(source, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    (filename,) = conversion_outputs(MODEL_DIR)
    output = output_dir / filename

    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, CohereAsrFeatureExtractor, CohereAsrV2ForConditionalGeneration

    tensors = load_file(source)
    assets = {name: (source.parent / name).read_bytes().decode("utf-8") for name in ASSETS}
    processor = json.loads(assets["processor_config.json"])
    extractor = CohereAsrFeatureExtractor.from_pretrained(source.parent, local_files_only=True)
    frontend = frontend_arrays(extractor)
    compare_frontend(frontend, extractor)
    tokenizer = AutoTokenizer.from_pretrained(source.parent, local_files_only=True)
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(
        source.parent, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    reference = reference_outputs(model, tokenizer, processor, extractor.feature_size)
    del model
    torch.save({"state_dict": tensors, "assets": assets, "frontend": frontend, "reference": reference}, output)
    validate_bundle(output, tensors, assets)
    print(
        f"Checkpoint bundle check and upstream log-mel check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}: {output}"
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion", default="default", help="conversion entry in model.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    conversions = load_and_validate_model(MODEL_DIR).get("conversion", {})
    if args.conversion not in conversions:
        parser.error(f"unknown conversion {args.conversion!r}; model.yaml declares: {', '.join(sorted(conversions))}")
    source = conversions[args.conversion]["source"]
    validate_source(source)
    path, *_ = Fetcher().fetch_source(source)
    convert(path, args.output_dir.resolve())


if __name__ == "__main__":
    main()
