"""Times a speech model's standalone inference for the shared speech measurement.

A model's inference script yields plain text from transcribe(audio, *, on_stage_end=None) and reports each stage
boundary through on_stage_end(stage). timed_transcribe() wraps that generator with a StageClock per recording, so
the benchmark scripts read it as speech_transcript describes a transcriber.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from .speech_transcript import StageClock, Step, Transcribe


def timed_transcribe(transcribe_text: Callable[..., Iterator[str]]) -> Transcribe:
    """Time the text updates of one recording, with a stage breakdown when the model reports boundaries."""

    def run(audio: Any) -> Iterator[Step]:
        clock = StageClock()
        updates = transcribe_text(audio, on_stage_end=clock.mark)
        if isinstance(updates, str):
            raise TypeError("transcribe() must yield text after each step, and it returned one string")
        for text in updates:
            yield clock.step(text) if clock.stage_seconds else clock.step_without_stages(text)

    return run
