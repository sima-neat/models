"""Fold the official Depth Anything V2 Small ONNX to 392x518 with surgery.py and verify parity in ONNX Runtime.

See docs/getting-started.md for setup and commands.
"""

import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
from model_registry.conversion import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session
from surgery import INPUT, INPUT_SHAPE, OUTPUT, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]

OFFICIAL_GRAPH = "model.onnx"
# The input distribution and tolerance are those of the surgery test that compares the batched projections with
# their source.
SEEDS = range(1, 6)
RTOL, ATOL = 1e-5, 1e-6


def convert(source, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graphs = [output_dir / name for name in conversion_outputs(MODEL_DIR)]
    with tempfile.TemporaryDirectory(prefix="depth_anything_v2_small_392x518-") as temporary:
        # The conversion outputs are the graphs compile.py compiles: folded, and folded with batched projections.
        prepared_graphs = prepare_model(source, Path(temporary))
        largest_differences = [compare_with_official(source, graph) for graph in prepared_graphs]
        for graph, output_graph in zip(prepared_graphs, output_graphs, strict=True):
            shutil.move(graph, output_graph)
    differences = ", ".join(
        f"{path.name} {difference:.2e}" for path, difference in zip(output_graphs, largest_differences)
    )
    print(
        f"Seeded ONNX Runtime depth check against the official ONNX passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest differences {differences}: {output_graphs[0]}"
    )
    return output_graphs


def validate_source(source):
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", OFFICIAL_GRAPH):
        raise ValueError(f"Expected the official ONNX file {OFFICIAL_GRAPH}, model.yaml declares {declared}")


def compare_with_official(official, graph):
    """Compare the depth of a rewritten graph with the official ONNX on each seed and return the largest difference."""
    sessions = [open_session(path) for path in (official, graph)]
    largest_difference = 0.0
    for seed in SEEDS:
        pixels = np.random.default_rng(seed).normal(size=INPUT_SHAPE).astype(np.float32)
        expected, actual = (session.run([OUTPUT], {INPUT: pixels})[0] for session in sessions)
        np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, err_msg=f"seed {seed}")
        largest_difference = max(largest_difference, float(np.max(np.abs(actual - expected))))
    return largest_difference


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
