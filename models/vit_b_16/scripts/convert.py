"""Fuse the attention projections of the official ViT-B/16 ONNX with surgery.py, and check the fused graph against
the official ONNX in ONNX Runtime.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/vit_b_16 default build/vit_b_16/onnx

It writes build/vit_b_16/onnx/model.onnx and prints "Seeded ONNX Runtime logits check against the official ONNX
passed with seeds 1-5, largest difference <difference>: <path>".
"""

import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
from model_utils.convert import fetch_source, parse_arguments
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
    """Compare the logits of the fused graph with the official ONNX on each seed and return the largest difference."""
    import onnxruntime as ort

    sessions = [ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]) for path in (official, graph)]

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
