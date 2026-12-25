"""Cut the official SSD-MobileNet V1 ONNX at its raw heads with surgery.py and verify them in ONNX Runtime.

See docs/getting-started.md for environment setup and commands.
"""

import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session
from surgery import HEADS, INPUT, NETWORK_INPUT, OUTPUTS, SOURCE_INPUTS, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]

OFFICIAL_GRAPH = "ssd_mobilenet_v1_12.onnx"
# An image whose size differs from the network's, so the official graph also resizes it.
IMAGE_SHAPE = (1, 480, 640, 3)
SEEDS = range(1, 6)
TOLERANCE = 1e-4


def convert(source, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"

    with tempfile.TemporaryDirectory(prefix="ssd_mobilenet_v1-") as temporary:
        work = Path(temporary)
        # compile.py compiles the graph that ends at its raw heads, so that graph is the one checked and published.
        cut_graph = prepare_model(source, work / "graphs")
        largest_difference = compare_with_official(source, cut_graph, work)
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


def compare_with_official(official, graph, directory):
    """Compare the heads with the complete official ONNX across SEEDS and return the largest difference."""
    # The official graph resizes and normalizes the image itself. Its own network input feeds the cut graph.
    probe = onnx.load(official)
    probed = [NETWORK_INPUT, *HEADS.values()]
    probe.graph.output.extend(onnx.helper.make_empty_tensor_value_info(name) for name in probed)
    onnx.save(probe, directory / "probe.onnx")
    reference, cut = open_session(directory / "probe.onnx"), open_session(graph)

    largest_difference = 0.0
    for seed in SEEDS:
        image = np.random.default_rng(seed).integers(0, 256, IMAGE_SHAPE, dtype=np.uint8)
        pixels, *expected = reference.run(probed, {SOURCE_INPUTS[0]: image})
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
