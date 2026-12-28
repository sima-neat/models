"""Tests for the transcription loop a speech model's accuracy.py runs and the transcript it reads."""

from __future__ import annotations

import pytest
from model_report import speech_accuracy
from model_report.speech_transcript import STAGES, StageClock, Step, final_transcript


def step(text):
    return Step(text, dict.fromkeys(STAGES, 0.0), 0.0)


def test_a_transcript_is_the_text_of_the_last_step_a_transcriber_yields():
    texts = ["", "Hello", "Hello {}"]
    assert final_transcript(lambda audio: (step(text.format(audio)) for text in texts), "world") == "Hello world"
    assert final_transcript(lambda audio: iter([]), "silence") == ""


def test_a_transcriber_that_returns_one_string_is_rejected():
    # Its characters would be read as the texts, and the transcript would be the last one.
    with pytest.raises(TypeError, match="it returned one string"):
        final_transcript(lambda audio: "Hello world", "audio")


def test_a_stage_clock_gives_each_stage_the_time_since_the_stage_before(monkeypatch):
    now = [10.0]
    monkeypatch.setattr("model_report.speech_transcript.time.perf_counter", lambda: now[0])
    clock = StageClock()
    steps = []
    for features, encoder, decoder in ((1, 2, 4), (8, 16, 32)):
        now[0] += features
        clock.mark("features")
        now[0] += encoder
        clock.mark("encoder")
        now[0] += decoder
        steps.append(clock.step(f"{len(steps) + 1} steps"))

    assert steps == [
        Step("1 steps", {"features": 1, "encoder": 2, "decoder": 4}, 7),
        Step("2 steps", {"features": 8, "encoder": 16, "decoder": 32}, 56),
    ]


def test_a_transcriber_that_yields_text_is_rejected():
    with pytest.raises(TypeError, match="built with StageClock.step"):
        final_transcript(lambda audio: iter(["Hello", "Hello world"]), "audio")


def test_a_stage_marked_twice_in_one_step_is_rejected():
    clock = StageClock()
    clock.mark("features")

    with pytest.raises(ValueError, match="already marked the stage features"):
        clock.mark("features")


@pytest.mark.parametrize("marked", [[], ["features"], ["encoder", "features"]])
def test_a_step_that_did_not_mark_its_stages_in_order_is_rejected(marked):
    clock = StageClock()
    for stage in marked:
        clock.mark(stage)

    with pytest.raises(ValueError, match="marks the stages features, encoder, decoder in order"):
        clock.step("text")


def test_a_step_without_stages_holds_the_time_since_the_step_before(monkeypatch):
    now = [10.0]
    monkeypatch.setattr("model_report.speech_transcript.time.perf_counter", lambda: now[0])
    clock = StageClock()
    steps = []
    for seconds in (3, 5):
        now[0] += seconds
        steps.append(clock.step_without_stages(f"{len(steps) + 1} steps"))

    assert steps == [Step("1 steps", {}, 3), Step("2 steps", {}, 5)]


def test_a_step_without_stages_that_marked_one_is_rejected():
    clock = StageClock()
    clock.mark("features")

    with pytest.raises(ValueError, match=r"marks none, and this one marked \['features'\]"):
        clock.step_without_stages("text")


def test_recordings_are_transcribed_in_order_one_at_a_time(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(speech_accuracy.time, "monotonic", lambda: clock[0])
    read = []

    def audio():
        for name in ("first", "second", "third"):
            read.append(name)
            yield name

    def transcribe(recording):
        # Only the recordings up to this one have been read: the dataset is not held in memory.
        assert read[-1] == recording
        clock[0] += 2
        yield step("partial")
        yield step(f"{recording} transcript")

    transcripts, seconds = speech_accuracy.transcribe_recordings(transcribe, audio(), total=3)

    assert transcripts == ["first transcript", "second transcript", "third transcript"]
    assert seconds == 6


def test_progress_names_the_first_recording_every_fiftieth_and_the_last(capsys):
    speech_accuracy.transcribe_recordings(lambda audio: iter([step("text")]), range(120), total=120)

    lines = capsys.readouterr().err.splitlines()
    assert [line.split()[0] for line in lines] == ["1/120", "50/120", "100/120", "120/120"]
