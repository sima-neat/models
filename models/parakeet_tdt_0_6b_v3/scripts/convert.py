"""Export Parakeet TDT 0.6B v3's encoder for one fixed audio window, its predictor and its joiner from the pinned
checkpoint with surgery.py, with the files the application reads beside them.

1. surgery.py rewrites the encoder in PyTorch, exports the graphs and writes runtime_config.json.
2. surgery.py's upstream_encoder_difference checks the graphs against the upstream model on seeded inputs.
3. Writes upstream's tokenizer and processor configuration unchanged, and the mel filters and analysis window the
   upstream feature extractor computes at load time with librosa, and checks that those arrays reproduce the
   extractor on seeded recordings.
4. Moves the declared conversion outputs, with model.onnx.ext, which holds the encoder's weights, from a temporary
   directory into --output-dir only once every check passed.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/parakeet_tdt_0_6b_v3 default build/parakeet_tdt_0_6b_v3/onnx

It writes build/parakeet_tdt_0_6b_v3/onnx/model.onnx with the other declared outputs and prints

    Upstream PyTorch/ONNX check and upstream log-mel check passed with seeds 440-442, largest encoder difference
    <difference>: .../build/parakeet_tdt_0_6b_v3/onnx/model.onnx
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
from model_registry.model import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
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
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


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


if __name__ == "__main__":
    main()
