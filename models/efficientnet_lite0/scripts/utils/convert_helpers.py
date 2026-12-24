"""Checkpoint config checks and PyTorch comparison for EfficientNet-Lite0's convert.py."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from model_utils.onnx_graph import open_session, synthetic_input


def validate_config(directory: Path, architecture: str, class_count: int) -> None:
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    declared = (config.get("architecture"), config.get("num_classes"))
    if declared != (architecture, class_count):
        raise ValueError(f"config.json declares {declared}, expected {(architecture, class_count)}")


def compare_with_pytorch(
    model: Any,
    path: Path,
    seeds: Sequence[int],
    interface: dict[str, list[int]],
    outputs: Sequence[str],
    *,
    rtol: float,
    atol: float,
) -> None:
    import torch

    session = open_session(path)

    for seed in seeds:
        sample = synthetic_input(seed, interface["pixel_values"])
        with torch.inference_mode():
            expected = model(torch.from_numpy(sample)).numpy()
        (actual,) = session.run(list(outputs), {"pixel_values": sample})
        require_matching_logits(expected, actual, interface["logits"], rtol=rtol, atol=atol)


def require_matching_logits(
    expected: np.ndarray,
    actual: np.ndarray,
    expected_shape: list[int],
    *,
    rtol: float,
    atol: float,
) -> None:
    if expected.shape != actual.shape or list(expected.shape) != expected_shape:
        raise ValueError(f"Expected logits of shape {expected_shape}, got {expected.shape} and {actual.shape}")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("Non-finite logits")
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg="logits")
