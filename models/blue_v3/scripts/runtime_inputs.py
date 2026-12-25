"""BlueV3 host inputs shared by the conversion and the compiled model's verification."""

import json
import shutil
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from vector_contract import MAX_SEQUENCE_LENGTH

ROPE_TABLE_KEY = "rope_sin_cos_by_length"
ROPE_BANK_SHAPE = (MAX_SEQUENCE_LENGTH, 1, 64, 1, MAX_SEQUENCE_LENGTH)
# "Good morning, how are you?" pronounced by BlueTTS's English front end.
CHECK_PHONEMES = "<en>ɡˈʊd mˈɔːɹnɪŋ, hˌaʊ ɑːɹ juː?</en>"


def stage_runtime_files(files: Iterable[tuple[str, Path]], directory: Path) -> None:
    """Lay out named conversion outputs as the package's runtime folder, with the dictionaries unpacked."""
    dictionaries = directory / "polyg2p_data"
    dictionaries.mkdir(parents=True)
    for name, path in files:
        if name != "english.npz":
            shutil.copyfile(path, directory / name)
            continue
        with np.load(path) as contents:
            for dictionary in contents.files:
                (dictionaries / dictionary).write_bytes(contents[dictionary].tobytes())


def check_token_ids(vocab: Path, length: int) -> np.ndarray:
    """The IDs [1, length] of a known sentence, repeated or cut to an exact text length."""
    mapping = json.loads(vocab.read_text(encoding="utf-8"))["char_to_id"]
    return np.resize(np.array([mapping[character] for character in CHECK_PHONEMES], np.int64), (1, length))


def load_voice(voice: Path) -> tuple[np.ndarray, np.ndarray]:
    """The voice's text style [1, 50, 256] and duration style [1, 8, 16]."""
    data = json.loads(voice.read_text(encoding="utf-8"))
    style, duration = (np.asarray(data[key]["data"], np.float32) for key in ("style_ttl", "style_dp"))
    return style.reshape(1, 50, 256), duration.reshape(1, 8, 16)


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
