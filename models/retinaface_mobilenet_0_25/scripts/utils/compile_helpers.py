"""Provide compile.py with the pairing of the compiler's outputs and the ONNX heads for numerical fidelity."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from surgery import OUTPUTS

# The compiler reads a four-axis ONNX output as channels-first and returns it channels-last. A head the ONNX
# gives as (1, rows, columns, values) therefore comes back as (1, columns, values, rows), and this restores it.
ONNX_LAYOUT = (0, 3, 1, 2)


def pair_outputs(
    expected: Sequence[np.ndarray], actual: Sequence[np.ndarray]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Pair each ONNX head with the compiler output that holds it, in the ONNX layout.

    The nine heads all differ in size, so the size names the output whatever order the compiler returns them in.
    """
    paired = {}
    for name, reference in zip(OUTPUTS, expected, strict=True):
        matches = [output for output in actual if output.size == reference.size]
        if len(matches) != 1:
            raise RuntimeError(
                f"{len(matches)} compiler outputs have the size of {name} {reference.shape}: "
                f"{[output.shape for output in actual]}"
            )

        restored = matches[0].transpose(ONNX_LAYOUT)
        if restored.shape != reference.shape:
            raise RuntimeError(f"{name}: compiler output {matches[0].shape} does not restore to {reference.shape}")

        paired[name] = (reference, restored)

    return paired
