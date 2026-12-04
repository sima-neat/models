"""Tests for the transcription loop a speech model's accuracy.py runs and the transcript it reads."""

from __future__ import annotations

import pytest
from model_report import speech_accuracy
from model_report.speech_transcript import final_transcript


def test_a_transcript_is_the_last_text_a_transcriber_yields():
    assert final_transcript(lambda audio: iter(["", "Hello", f"Hello {audio}"]), "world") == "Hello world"
    assert final_transcript(lambda audio: iter([]), "silence") == ""


def test_a_transcriber_that_returns_one_string_is_rejected():
    # Its characters would be read as the texts, and the transcript would be the last one.
    with pytest.raises(TypeError, match="it returned one string"):
        final_transcript(lambda audio: "Hello world", "audio")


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
        yield "partial"
        yield f"{recording} transcript"

    transcripts, seconds = speech_accuracy.transcribe_recordings(transcribe, audio(), total=3)

    assert transcripts == ["first transcript", "second transcript", "third transcript"]
    assert seconds == 6


def test_progress_names_the_first_recording_every_fiftieth_and_the_last(capsys):
    speech_accuracy.transcribe_recordings(lambda audio: iter(["text"]), range(120), total=120)

    lines = capsys.readouterr().err.splitlines()
    assert [line.split()[0] for line in lines] == ["1/120", "50/120", "100/120", "120/120"]
