"""Export SuperGlue outdoor's matcher with surgery.py and verify match parity against transformers.

See docs/getting-started.md for setup and commands.
"""

import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session, validate_export
from surgery import INPUTS, OUTPUT, load_superglue, prepare_model
from utils.convert_helpers import (
    compare_matches,
    couplings_matrix,
    reference_matcher,
    synthetic_pair,
    to_inputs,
)

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "model.safetensors"
INTERFACE = {**INPUTS, **OUTPUT}
# Synthetic pairs, and the least share of keypoints on which the exported and transformers' matches must agree.
SEEDS = range(123, 129)
MIN_ASSIGNMENT_AGREEMENT = 0.995


def convert(checkpoint, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"

    with tempfile.TemporaryDirectory(prefix="superglue_outdoor-") as temporary:
        graph = prepare_model(checkpoint, Path(temporary))
        validate_export(graph, INPUTS, OUTPUT)
        max_error = compare_outputs(load_superglue(checkpoint), graph)
        shutil.move(graph, output_graph)

    print(
        f"Seeded-pair transformers/ONNX match check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest coupling error {max_error:.1e}: {output_graph}"
    )

    return output_graph


def validate_source(source):
    declared = PurePosixPath(str(source.get("uri", ""))).name
    if declared != CHECKPOINT:
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared!r}")


def compare_outputs(superglue, graph):
    """Run transformers' layers and the exported graph on each seeded pair, require the same matches after Sinkhorn
    and match extraction, and return the largest coupling error."""
    import torch

    reference = reference_matcher(superglue)
    session = open_session(graph)
    errors = []

    for seed in SEEDS:
        pair = synthetic_pair(seed)
        with torch.inference_mode():
            expected = reference(*(torch.from_numpy(pair[name])[None] for name in INPUTS))[0].numpy()
        actual = couplings_matrix(session.run(None, to_inputs(pair))[0])
        compare_matches(expected, actual, MIN_ASSIGNMENT_AGREEMENT)
        errors.append(float(np.abs(actual - expected).max()))

    return max(errors)


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
