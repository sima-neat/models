"""BlueV3 host inputs shared by the conversion and the compiled model's verification."""

import json
from pathlib import Path

import numpy as np
from vector_contract import MAX_SEQUENCE_LENGTH

ROPE_TABLE_KEY = "rope_sin_cos_by_length"
ROPE_BANK_SHAPE = (MAX_SEQUENCE_LENGTH, 1, 64, 1, MAX_SEQUENCE_LENGTH)
# "Good morning, how are you?" pronounced by BlueTTS's English front end.
CHECK_PHONEMES = "<en>ɡˈʊd mˈɔːɹnɪŋ, hˌaʊ ɑːɹ juː?</en>"


def validation_inputs(text_encoder: Path, voice: Path, vocab: Path, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Exercise exact text lengths by repeating or truncating a known sequence of phoneme IDs."""
    import onnxruntime as ort

    mapping = json.loads(vocab.read_text(encoding="utf-8"))["char_to_id"]
    tokens = [mapping[character] for character in CHECK_PHONEMES]
    ids = np.resize(np.array(tokens, np.int64), (1, length))
    style = np.asarray(json.loads(voice.read_text(encoding="utf-8"))["style_ttl"]["data"], np.float32)
    feeds = {"text_ids": ids, "style_ttl": style, "text_mask": np.ones((1, 1, length), np.float32)}
    encoder = ort.InferenceSession(str(text_encoder), providers=["CPUExecutionProvider"])
    return encoder.run(["text_emb"], feeds)[0], style


def build_time_table(total_steps: int, frequencies: np.ndarray) -> np.ndarray:
    if total_steps < 1:
        raise ValueError(f"expected at least one Euler step, got {total_steps}")
    ratios = np.arange(total_steps, dtype=np.float32) / total_steps
    angles = ratios[:, None] * 1000.0 * frequencies
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=1).reshape(total_steps, 1, 64, 1, 1)


def pack_rope_input(table: np.ndarray, latent_mask: np.ndarray, text_mask: np.ndarray) -> np.ndarray:
    """Each rotary embedding uses the length of its own sequence."""
    lengths = []
    for mask in (latent_mask, text_mask):
        length = int(mask.sum())
        if not 1 <= length <= MAX_SEQUENCE_LENGTH or not np.array_equal(
            mask.ravel(), np.arange(MAX_SEQUENCE_LENGTH) < length
        ):
            raise ValueError("expected a nonempty prefix of ones followed by zero padding")
        lengths.append(length)
    return np.concatenate([table[length - 1] for length in lengths], axis=1)
