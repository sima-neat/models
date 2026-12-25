"""Provide convert.py, compile.py and calibration.py with one prompt's token IDs and the arrays both graphs take.

inference.py runs alone, so Efficientsam3RepvitM repeats these functions. A test compares the two.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from surgery import CONTEXT, FEATURES, VOCABULARY


def tokenize(prompt: str, tokenizer_json: Path) -> list[int]:
    """Return CLIP's token IDs with the start and end tokens, without padding."""
    from tokenizers import Tokenizer

    tokens = Tokenizer.from_file(str(tokenizer_json)).encode(prompt).ids
    if len(tokens) > CONTEXT:
        raise ValueError(f"prompt {prompt!r} has {len(tokens)} tokens, more than {CONTEXT}")

    return tokens


def one_hot(tokens: Sequence[int]) -> np.ndarray:
    """Return float32 [1, 16, 49408] with one row per token and zero rows for padding."""
    value = np.zeros((1, CONTEXT, VOCABULARY), np.float32)
    value[0, np.arange(len(tokens)), tokens] = 1

    return value


def pack_text(features: np.ndarray, tokens: Sequence[int]) -> np.ndarray:
    """Return float32 [1, 17, 256]: the 16 feature rows, then a row that marks the tokens."""
    text = np.zeros((1, CONTEXT + 1, FEATURES), np.float32)
    text[0, :CONTEXT] = np.asarray(features, np.float32).reshape(CONTEXT, FEATURES)
    text[0, CONTEXT, : len(tokens)] = 1

    return text
