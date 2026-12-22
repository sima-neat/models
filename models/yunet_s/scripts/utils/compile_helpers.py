"""Provide compile.py with YuNet's head-map pairing for the numerical fidelity comparison."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from surgery import OUTPUT_SHAPES, OUTPUTS


def head_maps_nchw(outputs: Sequence[Any]) -> list[np.ndarray]:
    """Return the quantized graph's 12 head maps in the converted ONNX's NCHW layout, in OUTPUTS order.

    The shared comparison pairs outputs by shape, but the cls and obj maps of a stride share one shape, so the maps pair
    by the graph's output order, which AFE keeps. AFE returns them channels-last.
    """
    if len(outputs) != len(OUTPUTS):
        raise RuntimeError(f"expected {len(OUTPUTS)} head maps, got {len(outputs)}")

    maps = []
    for name, output in zip(OUTPUTS, outputs, strict=True):
        batch, channels, height, width = OUTPUT_SHAPES[name]
        # Copied, because the compiler may reuse an output's storage on the next execute.
        array = np.array(output, dtype=np.float32)
        if array.shape == (batch, height, width, channels):
            array = array.transpose(0, 3, 1, 2)
        if array.shape != (batch, channels, height, width):
            raise RuntimeError(f"unexpected {name} shape {array.shape}")
        maps.append(array)
    return maps
