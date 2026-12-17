"""Export Parakeet TDT 0.6B v3's encoder for one fixed audio window, its predictor and its joiner from the pinned
checkpoint with surgery.py, with the files the application reads beside them.

surgery.py rewrites the encoder in PyTorch before it exports, and writes runtime_config.json. This script then
checks the graphs against the upstream model on seeded inputs with surgery.py's upstream_encoder_difference. It
writes upstream's tokenizer and processor configuration as they are, and the mel filters and analysis window the
upstream feature extractor computes at load time with librosa, and checks that those arrays reproduce the
extractor on seeded recordings. Every file is written to a temporary directory beside --output-dir, and only once
every check passed are the outputs conversion.outputs in model.yaml declares moved into --output-dir, with
model.onnx.ext, which holds the encoder's weights.
"""

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
from model_registry.conversion import conversion_outputs
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model
from surgery import (
    ENCODER_WEIGHTS_FILE,
    FRONTEND_FILE,
    PROCESSOR_FILE,
    TOKENIZER_FILE,
    prepare_model,
    upstream_encoder_difference,
)

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "model.safetensors"
# The processor and model configuration transformers reads beside the checkpoint.
ASSETS = ("config.json", "generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json")
SEEDS = range(440, 443)
# Samples of each seeded check recording: 3 s at 16 kHz.
CHECK_SAMPLES = 48000


def validate_source(source):
    declared = (source.get("entrypoint"), sorted(item["path"] for item in source.get("files", [])))
    expected = (CHECKPOINT, sorted((CHECKPOINT, *ASSETS)))
    if declared != expected:
        raise ValueError(f"Expected the checkpoint and files {expected}, model.yaml declares {declared}")


def feature_extractor(checkpoint_dir):
    """The upstream feature extractor of the checkpoint, loaded offline."""
    from transformers import ParakeetFeatureExtractor

    return ParakeetFeatureExtractor.from_pretrained(checkpoint_dir, local_files_only=True)


def frontend_arrays(extractor):
    """The mel filters and the analysis window the upstream feature extractor applies, as float32 tensors."""
    import torch

    return {
        "mel_filters": extractor.mel_filters.to(torch.float32).contiguous(),
        # The extractor builds this window inside each call and keeps no copy of it.
        "window": torch.hann_window(extractor.win_length, periodic=False, dtype=torch.float32),
    }


def log_mel(audio, frontend, extractor):
    """The extractor's normalized log-mel features of one recording, from the frontend arrays alone."""
    filters, window = frontend["mel_filters"].numpy(), frontend["window"].numpy()
    emphasized = np.concatenate((audio[:1], audio[1:] - np.float32(extractor.preemphasis) * audio[:-1]))
    padded = np.pad(emphasized, extractor.n_fft // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, extractor.n_fft)[:: extractor.hop_length]
    spectrum = np.fft.rfft(frames * np.pad(window, (extractor.n_fft - extractor.win_length) // 2), axis=-1)
    features = np.log((np.abs(spectrum) ** 2) @ filters.T + 2.0**-24)[: len(audio) // extractor.hop_length]
    return (features - features.mean(axis=0)) / (features.std(axis=0, ddof=1) + 1e-5)


def compare_frontend(frontend, extractor):
    """Check that the frontend arrays reproduce the upstream feature extractor on seeded recordings."""
    for seed in SEEDS:
        audio = np.random.default_rng(seed).uniform(-0.5, 0.5, CHECK_SAMPLES).astype(np.float32)
        expected = extractor(audio, sampling_rate=extractor.sampling_rate, return_tensors="np")["input_features"][0]
        actual = log_mel(audio, frontend, extractor)
        # The extractor returns one more frame, which its attention mask marks as padding.
        np.testing.assert_allclose(actual, expected[: len(actual)], rtol=1e-3, atol=1e-3)


def write_application_files(checkpoint_dir, converted_dir):
    """Write upstream's tokenizer and processor configuration as they are, and the log-mel frontend arrays."""
    for name in (TOKENIZER_FILE, PROCESSOR_FILE):
        shutil.copyfile(checkpoint_dir / name, converted_dir / name)
    frontend = frontend_arrays(feature_extractor(checkpoint_dir))
    np.savez(converted_dir / FRONTEND_FILE, **{name: array.numpy() for name, array in frontend.items()})


def compare_published_frontend(checkpoint_dir, converted_dir):
    """Check the written frontend.npz against the upstream feature extractor with compare_frontend."""
    import torch

    with np.load(converted_dir / FRONTEND_FILE) as published:
        frontend = {name: torch.from_numpy(published[name]) for name in published.files}
    compare_frontend(frontend, feature_extractor(checkpoint_dir))


def publish_outputs(converted_dir, output_dir):
    """Move every declared conversion output, and the encoder's external weights, into a new output_dir."""
    names = [*conversion_outputs(MODEL_DIR), ENCODER_WEIGHTS_FILE]
    missing = [name for name in names if not (converted_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"the conversion did not write {', '.join(missing)} in {converted_dir}")
    output_dir.mkdir()
    for name in names:
        (converted_dir / name).rename(output_dir / name)


def convert(source, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    # The fetched file set holds the checkpoint and its processor files side by side, as transformers loads them.
    checkpoint_dir = source.parent
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # On the output's filesystem, so moving the 2.4 GB of encoder weights into output_dir is a rename.
    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        converted_dir = Path(temporary)
        graphs = prepare_model(checkpoint_dir, converted_dir)
        encoder_difference = upstream_encoder_difference(checkpoint_dir, graphs)
        write_application_files(checkpoint_dir, converted_dir)
        compare_published_frontend(checkpoint_dir, converted_dir)
        publish_outputs(converted_dir, output_dir)
    encoder_graph = output_dir / graphs["model"].name
    print(
        f"Upstream PyTorch/ONNX check and upstream log-mel check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest encoder difference {encoder_difference:.2e}: {encoder_graph}"
    )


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
