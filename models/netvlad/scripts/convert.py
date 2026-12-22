"""Export NetVLAD from Patch-NetVLAD's checkpoint with surgery.py and check it against Patch-NetVLAD's forward.

See docs/getting-started.md for conversion setup and commands.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session, synthetic_input, validate_export
from surgery import INTERFACE, load_netvlad, prepare_model
from utils.convert_helpers import compare_descriptors, reference_descriptor, validate_state

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "pitts_WPCA4096.pth.tar"
FEATURE_DIM = 512
CLUSTERS = 64
DESCRIPTOR_DIM = 4096
# Checkpoint tensors besides VGG16's encoder. vladv1 has no assignment bias.
STATE_SHAPES = {
    "pool.centroids": (CLUSTERS, FEATURE_DIM),
    "pool.conv.weight": (CLUSTERS, FEATURE_DIM, 1, 1),
    "WPCA.0.weight": (DESCRIPTOR_DIM, CLUSTERS * FEATURE_DIM, 1, 1),
    "WPCA.0.bias": (DESCRIPTOR_DIM,),
}
SEEDS = range(123, 128)
# The export must match the reference, which runs the same float32 weights cluster by cluster in float64.
MIN_COSINE = 0.9999
ATOL = 1e-4


def convert(checkpoint: Path, output_dir: Path) -> Path:
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)
    reference = load_reference(checkpoint)

    with tempfile.TemporaryDirectory(prefix="netvlad-") as temporary:
        graph = prepare_model(checkpoint, Path(temporary))
        validate_export(
            graph,
            {"image": INTERFACE["image"]},
            {"descriptor": INTERFACE["descriptor"]},
            forbidden_ops=("Constant", "Shape"),
        )
        min_cosine = compare_outputs(reference, graph)
        shutil.move(graph, output_graph)

    print(
        f"NetVLAD reference check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"lowest descriptor cosine similarity {min_cosine:.8f}: {output_graph}"
    )

    return output_graph


def validate_source(source: dict[str, Any]) -> None:
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", CHECKPOINT):
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared}")


def load_reference(checkpoint: Path) -> Callable[[np.ndarray], np.ndarray]:
    """Patch-NetVLAD's descriptor of an NCHW image, from the checked checkpoint: its encoder in PyTorch, then its
    pooling in float64."""
    import torch

    encoder, pooling = load_netvlad(checkpoint)
    validate_state(pooling, STATE_SHAPES)

    def describe(image: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            features = encoder(torch.from_numpy(image))[0].numpy()

        return reference_descriptor(
            features,
            pooling["pool.centroids"],
            pooling["pool.conv.weight"],
            pooling["WPCA.0.weight"],
            pooling["WPCA.0.bias"],
        )

    return describe


def compare_outputs(reference: Callable[[np.ndarray], np.ndarray], graph: Path) -> float:
    session = open_session(graph)
    cosines = []

    for seed in SEEDS:
        image = synthetic_input(seed, INTERFACE["image"])
        actual = session.run(["descriptor"], {"image": image})[0]
        cosines.append(compare_descriptors(reference(image), actual, min_cosine=MIN_COSINE, atol=ATOL))

    return min(cosines)


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
