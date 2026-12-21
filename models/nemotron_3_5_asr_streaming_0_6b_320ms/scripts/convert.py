r"""Export Nemotron 3.5 ASR Streaming's cached encoder, predictor and joiner for 320 ms chunks from the pinned
checkpoint with surgery.py, with the files the application reads beside them.

1. Upstream keeps the encoder's streaming memory in Python cache objects, so surgery.py rewrites the model in
   PyTorch, exports the graphs and writes runtime_config.json.
2. Checks the encoder graph against upstream's streaming encoder on seeded features.
3. Writes upstream's tokenizer and processor configuration unchanged, and the mel filters and analysis window the
   upstream feature extractor builds with librosa.
4. Moves the declared conversion outputs, with model.onnx.ext, which holds the encoder's weights, from a temporary
   directory into --output-dir only once every check passed.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/nemotron_3_5_asr_streaming_0_6b_320ms default \
        build/nemotron_3_5_asr_streaming_0_6b_320ms/onnx

It writes build/nemotron_3_5_asr_streaming_0_6b_320ms/onnx/model.onnx with the other declared outputs and prints

    Upstream parity check passed: largest encoded error of consecutive chunks <error>, <error>: .../model.onnx
"""

import tempfile
from pathlib import Path

from model_registry.model import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from surgery import ENCODED, ENCODER_GRAPH, load_checkpoint, prepare_model
from utils.convert_helpers import (
    compare_with_upstream,
    encoder_chunks,
    parity_features,
    publish_outputs,
    upstream_chunks,
    write_application_files,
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

# Bound the threads of PyTorch and ONNX Runtime on a shared compile runner.
PARITY_THREADS = 2
PARITY_SEED = 440
# The second chunk runs on the memory the first one returned, so the check covers non-zero states.
PARITY_CHUNKS = 2
# Largest allowed difference between the exported encoder and upstream's streaming encoder on any `encoded` value.
# Measured from 1.3e-5 to 5.3e-4 on chunk 2 across Model Compiler machines, with ONNX Runtime 1.21.1 against PyTorch
# 2.8.0, on encoded values up to about 0.6. The limit leaves about twice the largest for another machine's arithmetic.
PARITY_TOLERANCE = 1e-3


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
        parity_errors = compare_outputs(checkpoint_dir, graphs["model"])

        write_application_files(checkpoint_dir, converted_dir)
        publish_outputs(converted_dir, output_dir, conversion_outputs(MODEL_DIR))

    measured = ", ".join(f"{error:.1e}" for error in parity_errors)
    encoder_graph = output_dir / ENCODER_GRAPH
    print(f"Upstream parity check passed: largest {ENCODED} error of consecutive chunks {measured}: {encoder_graph}")


def validate_source(source):
    declared = (
        source.get("type"),
        source.get("entrypoint"),
        sorted(item.get("path") for item in source.get("files", [])),
    )
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def compare_outputs(checkpoint_dir, encoder_graph):
    """Compare the encoder graph with upstream's streaming encoder on the same seeded features over consecutive chunks.

    Raises when they differ by more than PARITY_TOLERANCE, and returns the largest error of each chunk.
    """
    import torch

    torch.set_num_threads(PARITY_THREADS)
    model, sizes, _ = load_checkpoint(checkpoint_dir)
    features = parity_features(sizes, PARITY_CHUNKS, PARITY_SEED)
    expected = upstream_chunks(model, sizes, features)
    prompt = model.config.default_prompt_id

    # ONNX Runtime loads the weights again, so the PyTorch copy goes first.
    del model
    actual = encoder_chunks(encoder_graph, sizes, features, prompt, PARITY_THREADS)

    return compare_with_upstream(expected, actual, PARITY_TOLERANCE)


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
