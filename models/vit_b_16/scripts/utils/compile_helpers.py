"""Audit classifier MPKs and compare classifier logits with the ONNX reference for compile.py."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from calibration import MODEL_DIR
from model_utils.compile import audit_single_mla_mpk, component_parameters
from model_utils.fidelity import compare_with_onnx, write_fidelity_report
from surgery import OUTPUT

CLASSES = 1000


def audit_mpk(archive: Path, parameters: dict[str, Any]) -> None:
    """Require the whole classifier on one MLA segment, with no host code, and its float32 interface."""
    audit_single_mla_mpk(
        archive,
        input_bytes={parameters["input_name"]: math.prod(parameters["input_shape"]) * 4},
        output_bytes=[CLASSES * 4],
        output_kernel="cast_transform",
    )


def measure_fidelity(
    source: Path, quantized: Any, profile_id: str, samples: list[np.ndarray], output_dir: Path
) -> None:
    """Compare the reloaded model with the converted ONNX on the selected images."""
    parameters = component_parameters(MODEL_DIR, profile_id, "model")
    compared = compare_with_onnx(source, quantized, samples, parameters["input_name"], [OUTPUT])

    write_fidelity_report(MODEL_DIR, profile_id, compared, output_dir)
