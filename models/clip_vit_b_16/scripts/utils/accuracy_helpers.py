"""Provide accuracy.py with verified archive loading and RGB image decoding.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image


def load_verified_npz(path: Path, expected_sha256: str, *, error_message: str) -> dict[str, np.ndarray]:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError(error_message)

    with np.load(io.BytesIO(content), allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}


def decode_rgb(content: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(content)) as source:
        return np.asarray(source.convert("RGB"))
