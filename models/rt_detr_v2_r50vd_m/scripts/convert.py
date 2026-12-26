"""Export RT-DETRv2 R50vd-m's backbone and decoder from its authors' checkpoint and check them against PyTorch.

See docs/getting-started.md for environment setup and conversion commands.
"""

import shutil
import tempfile
from pathlib import Path, PurePosixPath

from model_registry.conversion import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from surgery import INPUT_SHAPE, MODEL_ID, prepare_model
from utils.convert_helpers import CONFIG, compare_with_pytorch, renamed_weights

MODEL_DIR = Path(__file__).resolve().parents[1]
# The source this conversion accepts: its type and the file's name.
SOURCE = ("file", "rtdetrv2_r50vd_m_7x_coco_ema.pth")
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
    actual = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if actual != SOURCE:
        raise ValueError(f"Expected the authors' checkpoint {SOURCE}, got {actual}")


def load_model(source):
    """Load the authors' checkpoint into the Transformers model, which was not published for this edition."""
    import torch
    from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection

    config = RTDetrV2Config(**CONFIG, decoder_method=DECODER_METHOD)
    detector = RTDetrV2ForObjectDetection._from_config(config, attn_implementation="eager")
    weights = torch.load(source, map_location="cpu", weights_only=True)["ema"]["module"]
    missing, unexpected = detector.load_state_dict(renamed_weights(weights), strict=False)
    # The detector lists its decoder's box and class heads a second time under these names.
    missing = [name for name in missing if not name.startswith(("bbox_embed.", "class_embed."))]
    if missing or unexpected:
        raise ValueError(f"Checkpoint does not match the model: missing {missing}, unexpected {unexpected}")
    return detector.cpu().float().eval()


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
