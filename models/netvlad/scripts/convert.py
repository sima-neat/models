"""Rebuild NetVLAD from Patch-NetVLAD's pitts_WPCA4096 checkpoint with surgery.py, export it, and check the
exported ONNX against Patch-NetVLAD's forward on seeded images.

surgery.py rebuilds the network in PyTorch with the rewrites the Model Compiler needs and exports model.onnx into a
temporary directory. This script compares that graph's descriptors with Patch-NetVLAD's own forward, its VGG16
encoder in PyTorch and its NetVLAD pooling and WPCA projection cluster by cluster in float64, and moves model.onnx
into --output-dir only once the check passed.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/netvlad default build/netvlad/onnx

It writes build/netvlad/onnx/model.onnx and ends with

    NetVLAD reference check passed with seeds 123-127, lowest descriptor cosine similarity <cosine>:
    .../build/netvlad/onnx/model.onnx
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from model_utils.convert import fetch_source, parse_arguments
from surgery import INTERFACE, NORM_EPS, load_netvlad, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "pitts_WPCA4096.pth.tar"
FEATURE_DIM = 512
CLUSTERS = 64
DESCRIPTOR_DIM = 4096
# Checkpoint tensors besides VGG16's encoder; vladv1 has no assignment bias.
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
        cosines = compare_graph_with_reference(reference, graph)
        shutil.move(graph, output_graph)
    print(
        f"NetVLAD reference check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"lowest descriptor cosine similarity {min(cosines):.8f}: {output_graph}"
    )
    return output_graph


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


def validate_source(source: dict[str, Any]) -> None:
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", CHECKPOINT):
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared}")


def validate_state(state: dict[str, Any]) -> None:
    """Require the vladv1 NetVLAD and 4096-D WPCA tensors surgery.py rebuilds, and no others besides VGG16."""
    shapes = {name: tuple(value.shape) for name, value in state.items() if not name.startswith("encoder.")}
    if shapes != STATE_SHAPES:
        raise ValueError(f"Unexpected NetVLAD checkpoint tensors: {shapes}")


def _l2_normalize(value: np.ndarray, axis: int) -> np.ndarray:
    return value / np.maximum(np.linalg.norm(value, axis=axis, keepdims=True), NORM_EPS)


def reference_descriptor(
    features: np.ndarray, centroids: np.ndarray, assignment: np.ndarray, wpca_weight: np.ndarray, wpca_bias: np.ndarray
) -> np.ndarray:
    """Patch-NetVLAD's NetVLAD forward and WPCA projection for one conv5_3 map (C, H, W), cluster by cluster."""
    local = _l2_normalize(features.reshape(features.shape[0], -1).astype(np.float64), axis=0)
    logits = assignment.reshape(len(centroids), -1).astype(np.float64) @ local
    soft = np.exp(logits - logits.max(axis=0))
    soft /= soft.sum(axis=0)
    vlad = np.stack(
        [((local - centroids[cluster, :, None]) * soft[cluster]).sum(axis=1) for cluster in range(len(centroids))]
    )
    vlad = _l2_normalize(_l2_normalize(vlad, axis=1).ravel(), axis=0)
    return _l2_normalize(wpca_weight.reshape(len(wpca_bias), -1) @ vlad + wpca_bias, axis=0)


def compare_descriptors(expected: np.ndarray, actual: np.ndarray) -> float:
    """Return the cosine similarity of two descriptors after checking shape, finiteness and closeness."""
    if actual.shape != tuple(INTERFACE["descriptor"]) or not np.isfinite(actual).all():
        raise ValueError(f"Unexpected or non-finite descriptor: {actual.shape}")
    actual = actual[0].astype(np.float64)
    cosine = float(np.dot(expected, actual) / (np.linalg.norm(expected) * np.linalg.norm(actual)))
    if cosine < MIN_COSINE:
        raise ValueError(f"Descriptor cosine similarity {cosine:.6f} is below {MIN_COSINE}")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL, err_msg="descriptor")
    return cosine


def load_reference(checkpoint: Path) -> Callable[[np.ndarray], np.ndarray]:
    """Patch-NetVLAD's descriptor of an NCHW image, from the checked checkpoint: its encoder in PyTorch, then its
    pooling in float64."""
    import torch

    encoder, pooling = load_netvlad(checkpoint)
    validate_state(pooling)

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


def compare_graph_with_reference(reference: Callable[[np.ndarray], np.ndarray], graph: Path) -> list[float]:
    """Require the graph's descriptor of each seeded image to match the reference; return each cosine similarity."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
    cosines = []
    for seed in SEEDS:
        image = np.random.RandomState(seed).normal(0, 1, INTERFACE["image"]).astype(np.float32)
        cosines.append(compare_descriptors(reference(image), session.run(["descriptor"], {"image": image})[0]))
    return cosines


if __name__ == "__main__":
    main()
