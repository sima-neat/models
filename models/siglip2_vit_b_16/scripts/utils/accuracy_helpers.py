"""Provide accuracy.py with verified archive loading, prompt canonicalization, and RGB image decoding.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

import hashlib
import io
import re
import string
from pathlib import Path

import numpy as np
from PIL import Image


def load_verified_npz(path: Path, expected_sha256: str, *, error_message: str) -> dict[str, np.ndarray]:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError(error_message)

    with np.load(io.BytesIO(content), allow_pickle=False) as arrays:
        return {name: arrays[name] for name in arrays.files}


def canonicalize(text: str, keep: str) -> str:
    """Big Vision text canonicalization: lowercase, replace underscores, strip punctuation except keep."""
    punctuation = str.maketrans("", "", string.punctuation)
    text = keep.join(part.translate(punctuation) for part in text.replace("_", " ").split(keep))

    return re.sub(r"\s+", " ", text.lower()).strip()


def decode_rgb(content: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(content)) as source:
        return np.asarray(source.convert("RGB"))
