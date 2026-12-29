"""Cut the official YuNet-s ONNX at its 12 raw head maps with surgery.py and verify them in ONNX Runtime.

See docs/getting-started.md for environment setup and commands.
"""

import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session
from surgery import HEADS, INPUT, INPUT_SHAPE, OUTPUTS, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]

OFFICIAL_GRAPH = "face_detection_yunet_2023mar.onnx"
SEEDS = range(1, 6)
# The cut keeps every value it returns: the Sigmoid is elementwise, and the dropped Transpose and Reshape only move
# values. Only ONNX Runtime's kernel choice for the cut graph can change the last bits.
TOLERANCE = 1e-5


def convert(source, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"

    with tempfile.TemporaryDirectory(prefix="yunet_s-") as temporary:
        # compile.py compiles the graph cut at its raw heads, so that graph is the one checked and published.
        cut_graph = prepare_model(source, Path(temporary))
        largest_difference = compare_with_official(source, cut_graph)
        shutil.move(cut_graph, output_graph)

    print(
        f"Seeded ONNX Runtime head check against the official ONNX passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest difference {largest_difference:.2e}: {output_graph}"
    )

    return output_graph


def validate_source(source):
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", OFFICIAL_GRAPH):
        raise ValueError(f"Expected the official ONNX file {OFFICIAL_GRAPH}, model.yaml declares {declared}")


def compare_with_official(official, graph):
    """Compare each cut head map, flattened as upstream flattens it, with the official output and return the largest
    difference."""
    sessions = [open_session(path) for path in (official, graph)]

    largest_difference = 0.0
    for seed in SEEDS:
        # YuNet reads BGR pixel values from 0 to 255.
        pixels = np.random.default_rng(seed).uniform(0, 255, INPUT_SHAPE).astype(np.float32)
        expected, actual = (session.run(OUTPUTS, {INPUT: pixels}) for session in sessions)
        for name, upstream, head in zip(OUTPUTS, expected, actual, strict=True):
            flattened = head.transpose(0, 2, 3, 1).reshape(upstream.shape[0], -1, HEADS[name.split("_")[0]])
            np.testing.assert_allclose(
                flattened, upstream, rtol=TOLERANCE, atol=TOLERANCE, err_msg=f"{name}, seed {seed}"
            )
            largest_difference = max(largest_difference, float(np.max(np.abs(flattened - upstream))))

    return largest_difference


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
