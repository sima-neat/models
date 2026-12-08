"""Transcribe a dataset's recordings for a speech model's accuracy.py.

Every speech model's accuracy.py runs this loop and scores its transcripts with speech_error_rates.error_rates(),
so one model's error rates compare with another's. Needs only the Python standard library, like the rest of
model_report.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

from . import log
from .speech_transcript import Transcribe, final_transcript

PROGRESS_EVERY = 50


def transcribe_recordings(transcribe: Transcribe, audio: Iterable[Any], *, total: int) -> tuple[list[str], float]:
    """Each recording's transcript, in order, and the seconds the recordings took together.

    Args:
        transcribe: The model's transcriber, as speech_transcript describes it.
        audio: Each recording's samples. An iterator is read one recording at a time, so a dataset need not fit
            in memory. Reading then counts toward the seconds.
        total: How many recordings audio holds, for the progress lines.
    """
    transcripts = []
    started = time.monotonic()
    for count, samples in enumerate(audio, start=1):
        transcripts.append(final_transcript(transcribe, samples))
        if count == 1 or count % PROGRESS_EVERY == 0 or count == total:
            log(f"{count}/{total} recordings, {(time.monotonic() - started) / count:.1f} s/recording")
    return transcripts, time.monotonic() - started
