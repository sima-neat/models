"""Fuse the official ViT-B/16 ONNX attention projections with surgery.py and verify logits in ONNX Runtime.

See docs/getting-started.md for environment setup and commands.
"""

import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session
from surgery import INPUT, OUTPUT, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]

OFFICIAL_GRAPH = "model.onnx"
INPUT_SHAPE = (1, 3, 224, 224)
# Seed 1 and the tolerance are those of the surgery test that compares the fused graph with its source.
SEEDS = range(1, 6)
TOLERANCE = 1e-5


def convert(source, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"

    with tempfile.TemporaryDirectory(prefix="vit_b_16-") as temporary:
        # The conversion output is the official graph with fused projections, which is the graph compile.py compiles.
        fused_graph = prepare_model(source, Path(temporary))
        largest_difference = compare_with_official(source, fused_graph)
        shutil.move(fused_graph, output_graph)

    print(
        f"Seeded ONNX Runtime logits check against the official ONNX passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest difference {largest_difference:.2e}: {output_graph}"
    )

    return output_graph


def validate_source(source):
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", OFFICIAL_GRAPH):
        raise ValueError(f"Expected the official ONNX file {OFFICIAL_GRAPH}, model.yaml declares {declared}")


def compare_with_official(official, graph):
    """Compare fused logits with the official ONNX across SEEDS and return the largest difference."""
    sessions = [open_session(path) for path in (official, graph)]

    largest_difference = 0.0
    for seed in SEEDS:
        pixels = np.random.default_rng(seed).uniform(-1, 1, INPUT_SHAPE).astype(np.float32)
        expected, actual = (session.run([OUTPUT], {INPUT: pixels})[0] for session in sessions)
        np.testing.assert_allclose(actual, expected, rtol=TOLERANCE, atol=TOLERANCE, err_msg=f"seed {seed}")
        largest_difference = max(largest_difference, float(np.max(np.abs(actual - expected))))

    return largest_difference


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
