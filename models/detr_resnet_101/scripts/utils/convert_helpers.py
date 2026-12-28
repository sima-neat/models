"""Check the DETR ResNet-101 checkpoint, synthetic inputs and ONNX Runtime comparisons for convert.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from model_utils.onnx_graph import open_session
from PIL import Image
from surgery import (
    INPUT,
    INPUT_HEIGHT,
    INPUT_SHAPE,
    INPUT_WIDTH,
    OUTPUTS,
    QUERY_COUNT,
    SOURCE_OUTPUT_SHAPES,
    SOURCE_OUTPUTS,
)

# The export's interface, before surgery.py rewrites it and cuts the box head before its sigmoid.
INTERFACE = {INPUT: INPUT_SHAPE, **SOURCE_OUTPUT_SHAPES}


def validate_config(directory: Path, *, backbone: str, dilation: bool) -> None:
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    declared = (config.get("model_type"), config.get("backbone"), config.get("dilation"), config.get("num_queries"))
    if declared != ("detr", backbone, dilation, QUERY_COUNT):
        raise ValueError(f"config.json declares {declared}, expected ('detr', {backbone!r}, {dilation}, {QUERY_COUNT})")


def synthetic_image(processor: Any, seed: int) -> Any:
    """Return a seeded random RGB image preprocessed as a PyTorch pixel_values tensor."""
    image = Image.fromarray(np.random.RandomState(seed).randint(0, 256, (INPUT_HEIGHT, INPUT_WIDTH, 3), dtype=np.uint8))
    size = {"height": INPUT_HEIGHT, "width": INPUT_WIDTH}

    return processor(images=image, size=size, return_tensors="pt")["pixel_values"]


def compare_with_export(export: Path, rewritten: Path, *, seed: int, tolerances: dict[str, float]) -> None:
    sample = np.random.default_rng(seed).standard_normal(INPUT_SHAPE, dtype=np.float32)
    expected = open_session(export).run(SOURCE_OUTPUTS, {INPUT: sample})
    actual = decoded_outputs(open_session(rewritten), sample)

    for name, reference, candidate in zip(SOURCE_OUTPUTS, expected, actual, strict=True):
        error = float(np.max(np.abs(candidate - reference)))
        if not np.isfinite(candidate).all() or error > tolerances[name]:
            raise RuntimeError(f"rewritten DETR output {name} differs from the converted graph by {error:.2e}")


def compare_with_pytorch(
    expected: list[list[np.ndarray]], samples: list[Any], graph: Path, *, rtol: float, atol: float
) -> None:
    session = open_session(graph)
    for sample, reference in zip(samples, expected, strict=True):
        actual = decoded_outputs(session, sample.numpy())
        compare_outputs(reference, actual, rtol=rtol, atol=atol)


def decoded_outputs(session: Any, sample: np.ndarray) -> list[np.ndarray]:
    """Run the rewritten graph and return its logits and sigmoid-decoded boxes."""
    logits, box_logits = session.run(OUTPUTS, {INPUT: sample})

    return [logits, 1 / (1 + np.exp(-box_logits))]


def compare_outputs(expected: list[np.ndarray], actual: list[np.ndarray], *, rtol: float, atol: float) -> None:
    for name, reference, candidate in zip(SOURCE_OUTPUTS, expected, actual, strict=True):
        if list(reference.shape) != INTERFACE[name] or reference.shape != candidate.shape:
            raise ValueError(f"Unexpected shape for {name}")

        if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
            raise ValueError(f"Non-finite output: {name}")

        np.testing.assert_allclose(candidate, reference, rtol=rtol, atol=atol, err_msg=name)
