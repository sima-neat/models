"""Config checks, ONNX validation, synthetic pairs and assignment comparison for LightGlue's convert.py."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from calibration import DESCRIPTOR_DIM, IMAGE_HEIGHT, IMAGE_WIDTH, KEYPOINTS, encoding, matches, normalized
from model_registry.dependencies import require_onnx_opset_version


def validate_config(directory: Path, architecture: dict[str, Any]) -> None:
    """Require config.json to match the matcher architecture surgery.py builds."""
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    declared = {key: config.get(key) for key in architecture}
    if declared != architecture:
        raise ValueError(f"config.json declares {declared}, expected {architecture}")


def validate_export(path: Path, interface: dict[str, list[int]]) -> None:
    """Require a valid, self-contained, static float32 ONNX graph at the pinned opset matching interface."""
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)
    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(interface):
        raise ValueError(f"Expected inputs and outputs {list(interface)}")
    for value in values:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != interface[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")
    dynamic = sorted({node.op_type for node in model.graph.node if node.op_type in {"Shape", "Size", "If", "Loop"}})
    if dynamic:
        raise ValueError(f"The folded export still computes shapes or control flow: {dynamic}")


def compare_assignment(expected: np.ndarray, actual: np.ndarray, atol: float) -> float:
    """Require the exported assignment to match transformers' within atol and keep the same matches.

    A pair whose assignment sits at the threshold may fall either side, so 1% of the matches may differ. Returns the
    largest assignment error.
    """
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError(f"Unexpected or non-finite assignment: {actual.shape} vs {expected.shape}")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, err_msg="assignment")
    reference = {tuple(row) for row in matches(expected).tolist()}
    exported = {tuple(row) for row in matches(actual).tolist()}
    if len(reference) < KEYPOINTS // 4:
        raise ValueError(f"transformers found only {len(reference)} matches in a pair built to have hundreds")
    if len(reference ^ exported) > len(reference) // 100:
        raise ValueError(
            f"The export matches {len(exported)} pairs and transformers {len(reference)}; "
            f"{len(reference ^ exported)} differ"
        )

    return float(np.abs(actual - expected).max())


def sample_pair(seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Two images' keypoints for one seed: image 1 sees most of image 0's keypoints, shifted and with noisy descriptors,
    in another order, so the pair has many true matches as well as unmatched keypoints."""
    rng = np.random.default_rng(seed)
    size = np.asarray([IMAGE_WIDTH, IMAGE_HEIGHT], np.float64)
    pixels0 = rng.uniform(0, 1, (KEYPOINTS, 2)) * size
    descriptors0 = rng.normal(0, 1, (KEYPOINTS, DESCRIPTOR_DIM))
    order = rng.permutation(KEYPOINTS)
    shared = order[: KEYPOINTS * 3 // 4]
    pixels1 = rng.uniform(0, 1, (KEYPOINTS, 2)) * size
    descriptors1 = rng.normal(0, 1, (KEYPOINTS, DESCRIPTOR_DIM))
    pixels1[: len(shared)] = np.clip(pixels0[shared] + rng.normal(0, 2, (len(shared), 2)) + [12.0, -7.0], 0, size - 1)
    descriptors1[: len(shared)] = descriptors0[shared] + rng.normal(0, 0.3, (len(shared), DESCRIPTOR_DIM))
    pair = []
    for pixels, descriptors in ((pixels0, descriptors0), (pixels1, descriptors1)):
        descriptors /= np.linalg.norm(descriptors, axis=1, keepdims=True)  # SuperPoint's descriptors are unit length
        pair.append((pixels.astype(np.float32), descriptors.astype(np.float32)))

    return pair


def onnx_inputs(pair: list[tuple[np.ndarray, np.ndarray]], input_names: Iterable[str]) -> dict[str, np.ndarray]:
    """A pair's ONNX inputs: each image's [512, C] encoding and descriptors as [1, C, 1, 512]."""
    arrays = []
    for pixels, descriptors in pair:
        arrays += [encoding(normalized(pixels)), descriptors]
    return {name: np.ascontiguousarray(array.T[None, :, None]) for name, array in zip(input_names, arrays)}
