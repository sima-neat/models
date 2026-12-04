"""How the shared speech measurement reads a transcript from a model.

A speech model's transcriber is called as transcribe(audio) with one recording's samples. It starts from fresh
model state and yields the text so far after each step, such as a window or a chunk, so a streaming model's
partial text can be read as it appears. The last text is the recording's transcript.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

Transcribe = Callable[[Any], Iterator[str]]


def final_transcript(transcribe: Transcribe, audio: Any) -> str:
    """One recording's transcript: the last text transcribe() yields, or "" when it yields none.

    Raises:
        TypeError: transcribe() returned one string, whose characters would be read as the texts.
    """
    texts = transcribe(audio)
    if isinstance(texts, str):
        raise TypeError("transcribe() must yield the text so far after each step, and it returned one string")
    transcript = ""
    for transcript in texts:
        pass
    return transcript
