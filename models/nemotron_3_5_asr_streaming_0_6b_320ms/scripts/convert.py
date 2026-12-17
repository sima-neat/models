"""Export Nemotron 3.5 ASR Streaming's cached encoder, predictor and joiner for 320 ms chunks from the pinned
checkpoint with surgery.py, with the files the application reads beside them.

Upstream keeps the encoder's streaming memory in Python cache objects, so surgery.py rewrites the model in PyTorch
before it exports, and writes runtime_config.json. This script then checks the encoder graph against upstream's
streaming encoder on seeded features with surgery.py's upstream_parity_errors. It writes upstream's tokenizer and
processor configuration as they are, and the mel filters and analysis window, which the upstream feature extractor
builds with librosa. Every file is written to a temporary directory beside --output-dir, and only once every check
passed are the outputs conversion.outputs in model.yaml declares moved into --output-dir, with model.onnx.ext,
which holds the encoder's weights.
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
    ENCODED,
    ENCODER_GRAPH,
    ENCODER_WEIGHTS_FILE,
    FRONTEND_FILE,
    PROCESSOR_CONFIG_FILE,
    TOKENIZER_FILE,
    prepare_model,
    upstream_parity_errors,
)

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "model.safetensors"
# The processor and model files transformers reads beside the checkpoint.
ASSETS = (
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
SOURCE = ("file_set", CHECKPOINT, sorted([CHECKPOINT, *ASSETS]))


def validate_source(source):
    declared = (
        source.get("type"),
        source.get("entrypoint"),
        sorted(item.get("path") for item in source.get("files", [])),
    )
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def frontend_arrays(directory):
    """The mel filters and the analysis window of the upstream feature extractor, as float32 arrays."""
    import torch
    from transformers import AutoProcessor

    extractor = AutoProcessor.from_pretrained(directory, local_files_only=True).feature_extractor
    return {
        "mel_filters": extractor.mel_filters.to(torch.float32).numpy(),
        # The extractor builds this window inside its STFT call and keeps no copy of it.
        "window": torch.hann_window(extractor.win_length, periodic=False, dtype=torch.float32).numpy(),
    }


def write_application_files(checkpoint_dir, converted_dir):
    """Write upstream's tokenizer and processor configuration as they are, and the log-mel frontend arrays."""
    for name in (TOKENIZER_FILE, PROCESSOR_CONFIG_FILE):
        shutil.copyfile(checkpoint_dir / name, converted_dir / name)
    np.savez(converted_dir / FRONTEND_FILE, **frontend_arrays(checkpoint_dir))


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
        parity_errors = upstream_parity_errors(checkpoint_dir, graphs["model"])
        write_application_files(checkpoint_dir, converted_dir)
        publish_outputs(converted_dir, output_dir)
    measured = ", ".join(f"{error:.1e}" for error in parity_errors)
    encoder_graph = output_dir / ENCODER_GRAPH
    print(f"Upstream parity check passed: largest {ENCODED} error of consecutive chunks {measured}: {encoder_graph}")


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
