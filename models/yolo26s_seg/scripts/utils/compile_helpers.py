"""Provide compile.py with YOLO26s-seg's float32 MPK interface sizes and single-MLA archive audit."""

from __future__ import annotations

import math
from pathlib import Path

from model_utils.compile import audit_single_mla_mpk
from surgery import INPUT, INPUT_SHAPE, OUTPUT_SHAPES, OUTPUTS

# MPK manifests record each public tensor's size in bytes. The MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INPUT_SHAPE) * 4}
OUTPUT_BYTES = [math.prod(OUTPUT_SHAPES[name]) * 4 for name in OUTPUTS]


def audit_mpk(archive: Path) -> None:
    """Require the whole network on one MLA segment, with no host code, and the converted graph's float32 interface.

    Every build profile ends in pass_through: the MPK returns the graph's float32 outputs unchanged.
    """
    audit_single_mla_mpk(archive, input_bytes=INPUT_BYTES, output_bytes=OUTPUT_BYTES, output_kernel="pass_through")
