"""How the shared speech measurement reads a transcript and its timing from a model.

A speech model's transcriber is called as transcribe(audio) with one recording's samples. It starts from fresh
model state and yields a Step after each step, such as a window or a chunk: the text so far, so a streaming
model's partial text can be read as it appears, the seconds the step took, and the seconds each of its stages took.
The last step's text is the recording's transcript.

The transcriber times its steps with a StageClock, so every speech model cuts a step the same way:

    clock = StageClock()
    for chunk in chunks:
        features = log_mel(chunk)
        clock.mark("features")
        encoded = encode(features)
        clock.mark("encoder")
        decoder.step(encoded)
        yield clock.step(text)

A transcriber that cannot time the stages apart, such as one that sends a whole recording to a server, marks no
stage and yields clock.step_without_stages(text).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

# The stages of one step, in the order a transcriber runs them: the audio frontend on the CPU, the encoder call
# with its tensors, and the token decoder with the text it gives.
STAGES = ("features", "encoder", "decoder")


@dataclass(frozen=True)
class Step:
    """One step of a transcription."""

    # The recording's text after this step.
    text: str
    # The seconds each of STAGES took in this step, or no entry when the transcriber cannot time them apart.
    stage_seconds: dict[str, float]
    # The seconds the whole step took.
    seconds: float


Transcribe = Callable[[Any], Iterator[Step]]


class StageClock:
    """Times each step of one recording's transcription, and the stages of a step.

    A transcriber creates one as the first thing it does for a recording, calls mark() where the features and the
    encoder stage end, and yields step(), which ends the decoder stage. What the transcriber does before a
    recording's first stage, such as resetting its state, counts toward the first step's features, and the time
    the caller spends between two steps counts toward the next step's features. A transcriber that cannot time
    the stages apart yields step_without_stages() in place of the marks and step().
    """

    def __init__(self) -> None:
        self.stage_started = time.perf_counter()
        self.stage_seconds: dict[str, float] = {}

    def mark(self, stage: str) -> None:
        """End a stage of the current step. The next stage starts here.

        Raises:
            ValueError: the step already marked this stage, whose first interval would be lost.
        """
        if stage in self.stage_seconds:
            raise ValueError(f"the step already marked the stage {stage}")
        now = time.perf_counter()
        self.stage_seconds[stage] = now - self.stage_started
        self.stage_started = now

    def step(self, text: str) -> Step:
        """End the step's last stage and return the step with the text so far."""
        self.mark(STAGES[-1])
        if tuple(self.stage_seconds) != STAGES:
            raise ValueError(f"a step marks the stages {', '.join(STAGES)} in order, not {list(self.stage_seconds)}")
        step = Step(text, self.stage_seconds, sum(self.stage_seconds.values()))
        self.stage_seconds = {}
        return step

    def step_without_stages(self, text: str) -> Step:
        """End a step whose stages cannot be timed apart and return it with the text so far.

        Raises:
            ValueError: the step marked a stage, whose time the step would not report.
        """
        if self.stage_seconds:
            raise ValueError(f"a step without stages marks none, and this one marked {list(self.stage_seconds)}")
        now = time.perf_counter()
        step = Step(text, {}, now - self.stage_started)
        self.stage_started = now
        return step


def transcription_steps(transcribe: Transcribe, audio: Any) -> list[Step]:
    """Every step transcribe() yields for one recording.

    Raises:
        TypeError: transcribe() returned one string or yielded text, which is the contract before Step.
    """
    steps = transcribe(audio)
    if isinstance(steps, str):
        raise TypeError("transcribe() must yield a Step after each step, and it returned one string")
    steps = list(steps)
    if not all(isinstance(step, Step) for step in steps):
        raise TypeError("transcribe() must yield a Step after each step, built with StageClock.step()")
    return steps


def final_transcript(transcribe: Transcribe, audio: Any) -> str:
    """One recording's transcript: the text of the last step transcribe() yields, or "" when it yields none."""
    steps = transcription_steps(transcribe, audio)
    return steps[-1].text if steps else ""
