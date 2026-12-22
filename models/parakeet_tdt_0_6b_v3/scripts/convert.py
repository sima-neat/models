"""Export Parakeet TDT 0.6B v3's encoder, predictor, joiner and runtime assets with surgery.py and verify parity.

See docs/getting-started.md for setup and commands.
"""

import tempfile
from pathlib import Path

import numpy as np
from model_registry.model import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from surgery import FRONTEND_FILE, WINDOW, load_checkpoint, prepare_model
from utils.convert_helpers import (
    compare_decoder,
    compare_encoder,
    feature_extractor,
    log_mel,
    publish_outputs,
    write_application_files,
)

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "model.safetensors"
# The processor and model configuration transformers reads beside the checkpoint.
ASSETS = ("config.json", "generation_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json")
# Threads PyTorch and ONNX Runtime each use in compare_outputs.
CHECK_THREADS = 4
SEEDS = range(440, 443)
# The largest difference the encoder check allows. In the Model Compiler environment the exported encoder
# measured at most 1.7e-4 from upstream on the seeded windows.
ENCODER_ATOL, ENCODER_RTOL = 3e-3, 2e-4
# The largest difference the predictor and joiner check allows.
DECODER_ATOL, DECODER_RTOL = 1e-4, 1e-4
# Samples of each seeded check recording: 3 s at 16 kHz.
CHECK_SAMPLES = 48000
# The largest difference between the log-mel features of the frontend arrays and of the upstream feature extractor.
FRONTEND_ATOL, FRONTEND_RTOL = 1e-3, 1e-3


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
        encoder_difference = compare_outputs(checkpoint_dir, graphs)

        write_application_files(checkpoint_dir, converted_dir)
        compare_published_frontend(checkpoint_dir, converted_dir)
        publish_outputs(converted_dir, output_dir, conversion_outputs(MODEL_DIR))

    encoder_graph = output_dir / graphs["model"].name
    print(
        f"Upstream PyTorch/ONNX check and upstream log-mel check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest encoder difference {encoder_difference:.2e}: {encoder_graph}"
    )


def validate_source(source):
    declared = (source.get("entrypoint"), sorted(item["path"] for item in source.get("files", [])))
    expected = (CHECKPOINT, sorted((CHECKPOINT, *ASSETS)))
    if declared != expected:
        raise ValueError(f"Expected the checkpoint and files {expected}, model.yaml declares {declared}")


def compare_outputs(checkpoint_dir, graphs):
    """Compare the exported graphs with the upstream model of checkpoint_dir on the same seeded inputs.

    Raises when they differ by more than the tolerances, and returns the encoder's largest difference.
    """
    import torch

    torch.set_num_threads(CHECK_THREADS)
    model = load_checkpoint(checkpoint_dir)

    encoder_difference = compare_encoder(
        graphs["model"], model, WINDOW, SEEDS, atol=ENCODER_ATOL, rtol=ENCODER_RTOL, threads=CHECK_THREADS
    )
    compare_decoder(graphs, model, SEEDS.start, atol=DECODER_ATOL, rtol=DECODER_RTOL, threads=CHECK_THREADS)

    return encoder_difference


def compare_published_frontend(checkpoint_dir, converted_dir):
    """Check the written frontend.npz against the upstream feature extractor with compare_frontend."""
    import torch

    with np.load(converted_dir / FRONTEND_FILE) as published:
        frontend = {name: torch.from_numpy(published[name]) for name in published.files}

    compare_frontend(frontend, feature_extractor(checkpoint_dir))


def compare_frontend(frontend, extractor):
    """Check that the frontend arrays reproduce the upstream feature extractor on seeded recordings."""
    for seed in SEEDS:
        audio = np.random.default_rng(seed).uniform(-0.5, 0.5, CHECK_SAMPLES).astype(np.float32)
        expected = extractor(audio, sampling_rate=extractor.sampling_rate, return_tensors="np")["input_features"][0]
        actual = log_mel(audio, frontend, extractor)
        # The extractor returns one more frame, which its attention mask marks as padding.
        np.testing.assert_allclose(actual, expected[: len(actual)], rtol=FRONTEND_RTOL, atol=FRONTEND_ATOL)


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
