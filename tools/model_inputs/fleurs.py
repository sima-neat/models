"""Read the test split of a FLEURS dataset from its extracted directory: the recordings and their audio.

A speech model's performance.py and accuracy.py import this module, so every speech model reads the same
recordings in the same order. It is therefore a benchmark fingerprint input of every speech model. It needs NumPy,
which PyNeat's environment on a DevKit has.

The directory holds test.tsv, with FLEURS's seven tab-separated columns per recording, and audio/test/, with one
16 kHz mono WAV per row.
"""

from __future__ import annotations

import random
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLIT = "test"
SAMPLE_RATE = 16000
# A performance run transcribes at least this much speech, so a model that works in windows runs many of them.
PERFORMANCE_SECONDS = 30

# test.tsv: sentence ID, file name, raw transcription, normalized transcription, characters, sample count, gender.
_COLUMNS = 7
_FILENAME, _RAW_TRANSCRIPTION, _SAMPLE_COUNT = 1, 2, 5
# The WAV format tags this module reads.
_PCM, _IEEE_FLOAT = 1, 3
# A WAV format chunk's fixed fields: format tag, channels, sample rate, byte rate, block size, bits per sample.
_FORMAT_BYTES = 16


@dataclass(frozen=True)
class Recording:
    """One row of test.tsv."""

    filename: str
    # As FLEURS wrote it, with case and punctuation: the reference a transcript is scored against.
    transcription: str
    sample_count: int


def recordings(dataset: Path) -> list[Recording]:
    """Every recording of the split, in filename order.

    Raises:
        ValueError: test.tsv is not the original FLEURS file, or it names a file twice or inside a folder.
    """
    listing = dataset / f"{SPLIT}.tsv"
    rows = [line.split("\t") for line in listing.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise ValueError(f"{listing} lists no recording")
    listed: dict[str, Recording] = {}
    for line, row in enumerate(rows, start=1):
        if len(row) != _COLUMNS:
            raise ValueError(
                f"expected the original {_COLUMNS}-column FLEURS {SPLIT}.tsv, "
                f"and line {line} of {listing} holds {len(row)} columns"
            )
        filename, sample_count = row[_FILENAME], row[_SAMPLE_COUNT]
        if Path(filename).name != filename or not filename.endswith(".wav"):
            raise ValueError(f"expected a WAV file name without folders in line {line} of {listing}: {filename!r}")
        if filename in listed:
            raise ValueError(f"{listing} lists {filename} twice, and line {line} is the second")
        if not sample_count.isdecimal():
            raise ValueError(f"expected a sample count in line {line} of {listing}: {sample_count!r}")
        listed[filename] = Recording(filename, row[_RAW_TRANSCRIPTION], int(sample_count))
    # FLEURS repeats a sentence ID across speakers, so only the file name orders the rows.
    return [listed[filename] for filename in sorted(listed)]


def sample(available: list[Recording], limit: int | None) -> list[Recording]:
    """Every recording, or with a limit the same seeded sample of that many, in filename order."""
    if limit is None:
        return available
    return sorted(random.Random(0).sample(available, limit), key=lambda recording: recording.filename)


def performance_recordings(dataset: Path) -> list[Recording]:
    """The first recordings in filename order that together hold at least PERFORMANCE_SECONDS of audio.

    Raises:
        ValueError: the split holds less audio than that.
    """
    selected, sample_count = [], 0
    for recording in recordings(dataset):
        selected.append(recording)
        sample_count += recording.sample_count
        if sample_count >= PERFORMANCE_SECONDS * SAMPLE_RATE:
            return selected
    raise ValueError(f"{dataset} holds less than {PERFORMANCE_SECONDS} s of audio")


def window_clips(dataset: Path, window_seconds: float, count: int) -> list[list[Recording]]:
    """The first `count` clips in filename order, each the consecutive recordings that fit in window_seconds.

    A model that transcribes one fixed window pads shorter audio with silence, so its performance measured on one
    short recording per request is mostly the padding's. A clip fills the window as far as whole recordings fit.

    Raises:
        ValueError: a recording alone is longer than the window, or the split gives fewer than `count` clips.
    """
    limit = window_seconds * SAMPLE_RATE
    clips: list[list[Recording]] = []
    clip: list[Recording] = []
    sample_count = 0
    for recording in recordings(dataset):
        if recording.sample_count > limit:
            raise ValueError(
                f"{recording.filename} holds {recording.sample_count / SAMPLE_RATE:.1f} s, "
                f"more than the {window_seconds} s window"
            )
        if clip and sample_count + recording.sample_count > limit:
            clips.append(clip)
            clip, sample_count = [], 0
        clip.append(recording)
        sample_count += recording.sample_count
    if clip:
        clips.append(clip)
    if len(clips) < count:
        raise ValueError(f"{dataset} gives {len(clips)} clips of at most {window_seconds} s, fewer than {count}")
    return clips[:count]


def read_audio(dataset: Path, recording: Recording) -> np.ndarray:
    """The recording's samples as float32, with full scale at 1.

    Raises:
        ValueError: the file is not a 16 kHz mono PCM16 or float32 WAV, holds a value that is not finite, or
            holds another sample count than test.tsv gives.
    """
    path = dataset / "audio" / SPLIT / recording.filename
    audio = _wav_samples(path)
    if len(audio) != recording.sample_count:
        raise ValueError(f"{path} holds {len(audio)} samples, and {SPLIT}.tsv gives {recording.sample_count}")
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"expected nonempty finite audio: {path}")
    return audio


def _wav_samples(path: Path) -> np.ndarray:
    """A 16 kHz mono WAV's samples as float32. FLEURS stores float32 samples, which Python's wave module reads
    only from version 3.15 on."""
    data = path.read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"{path} is not a WAV file")
    chunks = {}
    offset = 12
    while offset + 8 <= len(data):
        name, size = struct.unpack_from("<4sI", data, offset)
        chunks.setdefault(name, data[offset + 8 : offset + 8 + size])
        # A chunk of odd size is followed by one padding byte.
        offset += 8 + size + size % 2
    if not {b"fmt ", b"data"} <= set(chunks):
        raise ValueError(f"{path} holds no format or no audio chunk")
    if len(chunks[b"fmt "]) < _FORMAT_BYTES:
        raise ValueError(f"{path} holds a format chunk of {len(chunks[b'fmt '])} bytes, and a WAV's holds 16 or more")
    encoding, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", chunks[b"fmt "])
    if channels != 1 or rate != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz mono audio, found {rate} Hz with {channels} channels: {path}")
    if (encoding, bits) not in ((_PCM, 16), (_IEEE_FLOAT, 32)):
        raise ValueError(f"expected PCM16 or float32 samples, found format {encoding} with {bits} bits: {path}")
    samples = chunks[b"data"]
    if len(samples) % (bits // 8):
        raise ValueError(f"{path} ends inside a sample: its audio chunk holds {len(samples)} bytes")
    if encoding == _PCM:
        return np.frombuffer(samples, "<i2").astype(np.float32) / 32768
    return np.frombuffer(samples, "<f4").astype(np.float32)
