"""Name and order the raw heads of the SSD-MobileNet V2 ONNX with surgery.py and verify them in ONNX Runtime.

See docs/getting-started.md for environment setup and commands.
"""

import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session
from surgery import HEADS, INPUT, INPUT_SHAPE, NETWORK_INPUT, OUTPUTS, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]

OFFICIAL_GRAPH = "ssd-mobilenet-v2.onnx"
SEEDS = range(1, 6)
TOLERANCE = 1e-4


def convert(source, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"

    with tempfile.TemporaryDirectory(prefix="ssd_mobilenet_v2-") as temporary:
        work = Path(temporary)
        # compile.py compiles the graph that ends at its raw heads, so that graph is the one checked and published.
        cut_graph = prepare_model(source, work / "graphs")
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
    """Compare the heads with the official ONNX across SEEDS and return the largest difference."""
    reference, cut = open_session(official), open_session(graph)

    largest_difference = 0.0
    for seed in SEEDS:
        pixels = np.random.default_rng(seed).uniform(-1, 1, INPUT_SHAPE).astype(np.float32)
        expected = reference.run(list(HEADS.values()), {NETWORK_INPUT: pixels})
        actual = cut.run(OUTPUTS, {INPUT: pixels})

        for name, reference_head, head in zip(OUTPUTS, expected, actual, strict=True):
            np.testing.assert_allclose(
                head, reference_head, rtol=TOLERANCE, atol=TOLERANCE, err_msg=f"{name}, seed {seed}"
            )
            largest_difference = max(largest_difference, float(np.max(np.abs(head - reference_head))))

    return largest_difference


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
