"""Read a split of a LibriSpeech dataset from its extracted directory: the recordings, their transcripts and audio.

A speech model's accuracy.py imports this module for LibriSpeech test-other, so every speech model reads the same
recordings in the same order. It is therefore an accuracy fingerprint input of every model that evaluates
LibriSpeech. It needs NumPy, which PyNeat's environment on a DevKit has.

The directory keeps LibriSpeech's layout: <split>/<speaker>/<chapter>/ holds one <speaker>-<chapter>-<utterance>.wav
per recording and <speaker>-<chapter>.trans.txt, which gives each recording's transcript as "<utterance ID> <TEXT>".
The registered archive holds each upstream FLAC decoded to 16 kHz mono PCM16 WAV, because PyNeat's environment
decodes no FLAC. fleurs.py reads WAV files too, for FLEURS's layout; the two readers merge only in a change that
remeasures every speech model, because fleurs.py is an input of both speech stages.
"""

from __future__ import annotations

import random
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLIT = "test-other"
SAMPLE_RATE = 16000
TRANSCRIPT_SUFFIX = ".trans.txt"

# The WAV format tag of PCM samples, and the fixed fields of a format chunk: format tag, channels, sample rate,
# byte rate, block size, bits per sample.
_PCM = 1
_FORMAT_BYTES = 16


@dataclass(frozen=True)
class Recording:
    """One line of a chapter's transcript file."""

    # <speaker>-<chapter>-<utterance>.wav, unique across the split.
    filename: str
    # As LibriSpeech wrote it, in upper case without punctuation but apostrophes: the reference a transcript is
    # scored against.
    transcription: str
    sample_count: int


def recordings(dataset: Path) -> list[Recording]:
    """Every recording of the split, in filename order.

    Raises:
        ValueError: the split holds no transcript file, a transcript line is not "<utterance ID> <TEXT>", an ID is
            listed twice or belongs to another chapter, or a recording's WAV is missing, empty, or not 16 kHz mono
            PCM16.
    """
    split = dataset / SPLIT
    listings = sorted(split.rglob(f"*{TRANSCRIPT_SUFFIX}"))
    if not listings:
        raise ValueError(f"{split} holds no {TRANSCRIPT_SUFFIX} file")
    listed: dict[str, Recording] = {}
    for listing in listings:
        chapter = listing.name[: -len(TRANSCRIPT_SUFFIX)]
        for line_number, line in enumerate(listing.read_text(encoding="utf-8").splitlines(), start=1):
            utterance, separator, text = line.partition(" ")
            if not separator or not text.strip():
                raise ValueError(f"expected '<utterance ID> <TEXT>' in line {line_number} of {listing}: {line!r}")
            if not utterance.startswith(f"{chapter}-"):
                raise ValueError(f"line {line_number} of {listing} names {utterance!r}, not a recording of {chapter}")
            if utterance in listed:
                raise ValueError(f"{utterance} is listed twice, and line {line_number} of {listing} is the second")
            path = listing.with_name(f"{utterance}.wav")
            if not path.is_file():
                raise ValueError(f"{listing} lists {utterance}, and {path} is missing")
            _, size = _pcm16_audio(path)
            listed[utterance] = Recording(path.name, text, size // 2)
    return [listed[utterance] for utterance in sorted(listed)]


def sample(available: list[Recording], limit: int | None) -> list[Recording]:
    """Every recording, or with a limit the same seeded sample of that many, in filename order."""
    if limit is None:
        return available
    return sorted(random.Random(0).sample(available, limit), key=lambda recording: recording.filename)


def read_audio(dataset: Path, recording: Recording) -> np.ndarray:
    """The recording's samples as float32, with full scale at 1.

    Raises:
        ValueError: the file is not a 16 kHz mono PCM16 WAV, or holds another sample count than recordings() read.
    """
    speaker, chapter, _ = recording.filename.split("-")
    path = dataset / SPLIT / speaker / chapter / recording.filename
    offset, size = _pcm16_audio(path)
    if size // 2 != recording.sample_count:
        raise ValueError(f"{path} holds {size // 2} samples, and its listing gave {recording.sample_count}")
    with path.open("rb") as stream:
        stream.seek(offset)
        data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"{path} ends inside its audio chunk: it holds {len(data)} of {size} bytes")
    return np.frombuffer(data, "<i2").astype(np.float32) / 32768


def _pcm16_audio(path: Path) -> tuple[int, int]:
    """Where a 16 kHz mono PCM16 WAV's samples start and how many bytes they hold, read from its chunk headers alone,
    so listing a split opens no recording in full."""
    with path.open("rb") as stream:
        if stream.read(4) != b"RIFF" or stream.read(8)[4:] != b"WAVE":
            raise ValueError(f"{path} is not a WAV file")
        encoding = None
        while len(header := stream.read(8)) == 8:
            name, size = struct.unpack("<4sI", header)
            if name == b"fmt ":
                if size < _FORMAT_BYTES:
                    raise ValueError(f"{path} holds a format chunk of {size} bytes, and a WAV's holds 16 or more")
                chunk = stream.read(size + size % 2)
                if len(chunk) < _FORMAT_BYTES:
                    raise ValueError(f"{path} ends inside its format chunk")
                encoding, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", chunk)
                if channels != 1 or rate != SAMPLE_RATE:
                    raise ValueError(
                        f"expected {SAMPLE_RATE} Hz mono audio, found {rate} Hz with {channels} channels: {path}"
                    )
                if (encoding, bits) != (_PCM, 16):
                    raise ValueError(f"expected PCM16 samples, found format {encoding} with {bits} bits: {path}")
            elif name == b"data":
                if encoding is None:
                    raise ValueError(f"{path} holds its audio chunk before its format chunk")
                if size % 2:
                    raise ValueError(f"{path} ends inside a sample: its audio chunk holds {size} bytes")
                if not size:
                    raise ValueError(f"expected nonempty audio: {path}")
                return stream.tell(), size
            else:
                # A chunk of odd size is followed by one padding byte.
                stream.seek(size + size % 2, 1)
    raise ValueError(f"{path} holds no format or no audio chunk")
