"""Bundle the pinned Parakeet TDT 0.6B v3 checkpoint, its processor files and its log-mel frontend arrays for
surgery.py, with no graph change and no ONNX export.

surgery.py rewrites the model in PyTorch at compile time, so the bundle holds every tensor and every processor
file unchanged. It adds the two arrays the upstream feature extractor computes at load time, its mel filters and
its analysis window, because the Model Compiler environment has no librosa to compute the filters with.
"""

import argparse
from pathlib import Path

import numpy as np
from model_registry.conversion import conversion_outputs
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "model.safetensors"
# The processor and model configuration surgery.py restores the checkpoint with, kept as their original text.
ASSETS = ("config.json", "generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json")
SEEDS = range(440, 443)
# Samples of each seeded check recording: 3 s at 16 kHz.
CHECK_SAMPLES = 48000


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
    """The extractor's normalized log-mel features of one recording, from the bundled arrays alone."""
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
        # The extractor returns one more frame, which its attention mask marks as padding.
        np.testing.assert_allclose(actual, expected[: len(actual)], rtol=1e-3, atol=1e-3)


def validate_bundle(path, tensors, assets):
    """Check that the written bundle loads without pickled code and holds every tensor and file unchanged."""
    import torch

    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if set(bundle) != {"state_dict", "assets", "frontend"}:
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
    from transformers import ParakeetFeatureExtractor

    tensors = load_file(source)
    assets = {name: (source.parent / name).read_bytes().decode("utf-8") for name in ASSETS}
    extractor = ParakeetFeatureExtractor.from_pretrained(source.parent, local_files_only=True)
    frontend = frontend_arrays(extractor)
    compare_frontend(frontend, extractor)
    torch.save({"state_dict": tensors, "assets": assets, "frontend": frontend}, output)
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
