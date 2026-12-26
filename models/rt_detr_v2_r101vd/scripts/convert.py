"""Export RT-DETRv2 R101vd's backbone and decoder from its Hugging Face checkpoint and check them against PyTorch.

See docs/getting-started.md for environment setup and conversion commands.
"""

import shutil
import tempfile
from pathlib import Path

from model_registry.conversion import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from surgery import INPUT_SHAPE, MODEL_ID, prepare_model
from utils.convert_helpers import compare_with_pytorch, validate_config

MODEL_DIR = Path(__file__).resolve().parents[1]
# The Hugging Face files this conversion accepts: type, entrypoint and every fetched path.
SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json", "preprocessor_config.json"])
# How the decoder's deformable attention samples its value maps: bilinear grid_sample ("default"),
# or the rounded-index "discrete" sampling the RT-DETRv2 authors offer for deployment.
DECODER_METHOD = "default"
# Fixed synthetic inputs the two graphs are compared with PyTorch on.
SEEDS = (123, 456, 789)
# The share of each output's values that must match PyTorch, and how closely. BoxTable is up to 4e-4 off, and the
# decoder's layers amplify that for a few queries.
TOLERANCES = {"scores": (1.0, 1e-3), "boxes": (0.99, 2e-3), "logits": (0.99, 4e-2)}


def convert(source, output_dir):
    import torch

    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_graphs = [output_dir / name for name in conversion_outputs(MODEL_DIR)]

    torch.set_num_threads(4)
    validate_config(source.parent)
    detector = load_model(source)

    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-") as temporary:
        graphs = prepare_model(detector, Path(temporary) / "graphs")
        largest = compare_with_pytorch(detector, *graphs, seeds=SEEDS, shape=INPUT_SHAPE, tolerances=TOLERANCES)

        # Only graphs that passed the check reach the output directory.
        output_dir.mkdir(parents=True)
        for graph, output_graph in zip(graphs, output_graphs, strict=True):
            shutil.move(graph, output_graph)

    differences = ", ".join(f"{name} {error:.1e}" for name, error in largest.items())
    names = ", ".join(str(path) for path in output_graphs)
    print(f"PyTorch check passed with seeds {list(SEEDS)} (largest differences: {differences}): {names}")
    return output_graphs


def validate_source(source):
    actual = (
        source.get("type"),
        source.get("entrypoint"),
        [item.get("path") for item in source.get("files", [])],
    )
    if actual != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, got {actual}")


def load_model(source):
    """Load the checkpoint locally with the decoder sampling method the graphs use."""
    from transformers import RTDetrV2ForObjectDetection

    detector, loading = RTDetrV2ForObjectDetection.from_pretrained(
        source.parent,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
        decoder_method=DECODER_METHOD,
        output_loading_info=True,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Checkpoint does not match the model: {loading}")
    if detector.config.decoder_method != DECODER_METHOD:
        raise ValueError(f"Expected decoder_method {DECODER_METHOD!r}, got {detector.config.decoder_method!r}")
    return detector.cpu().float().eval()


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
