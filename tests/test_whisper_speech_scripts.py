"""Tests for the code that runs each Whisper model through Neat's GenAI server.

The three Whisper models hold the same scripts, and their tests.yaml skips the stage tests until the first
DevKit reports exist, so these tests run the scripts on a host.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest
from model_report.speech_transcript import Step

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["whisper_small", "whisper_medium", "whisper_large_v3_turbo"]


def load_script(model: str, stage: str) -> types.ModuleType:
    path = ROOT / "models" / model / "scripts" / f"{stage}.py"
    spec = importlib.util.spec_from_file_location(f"{model}_{stage}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=MODELS)
def model(request) -> str:
    return request.param


@pytest.fixture
def model_dir(model) -> Path:
    """The folder the shared speech fixtures load scripts from."""
    return ROOT / "models" / model


@pytest.fixture
def served(monkeypatch):
    """Stands in for the server and the HTTP call: records each started deployment and each request, and
    answers a request with the next transcript."""
    state = types.SimpleNamespace(deployments=[], requests=[], transcripts=[], stopped=0)

    class Server:
        def __init__(self, options):
            self.options = options

        def add_model(self, deployment, name):
            state.deployments.append((deployment, name))

        def start(self):
            pass

        def stop(self):
            state.stopped += 1

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    def urlopen(request, timeout):
        state.requests.append(request)
        return Response(json.dumps({"text": state.transcripts.pop(0)}).encode())

    state.genai = types.SimpleNamespace(GenAIServerOptions=types.SimpleNamespace, GenAIServer=Server)
    monkeypatch.setitem(sys.modules, "pyneat", types.SimpleNamespace(genai=state.genai))
    state.urlopen = urlopen
    return state


def test_a_recording_is_uploaded_as_a_pcm16_wav_at_the_fleurs_sample_rate(model):
    accuracy = load_script(model, "accuracy")

    upload = accuracy.wav_upload(np.array([0.0, 0.5, -1.0, 1.0, 2.0], np.float32))

    with wave.open(io.BytesIO(upload)) as stream:
        assert (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) == (1, 2, 16000)
        samples = np.frombuffer(stream.readframes(5), "<i2")
    # A sample past full scale is clipped.
    assert samples.tolist() == [0, 16384, -32767, 32767, 32767]


def test_a_request_asks_the_served_model_for_the_whole_transcript_with_language_detection(model):
    accuracy = load_script(model, "accuracy")

    request = accuracy.transcription_request("http://127.0.0.1:1234", b"RIFFwav")

    assert request.full_url == "http://127.0.0.1:1234/v1/audio/transcriptions"
    boundary = request.get_header("Content-type").removeprefix("multipart/form-data; boundary=")
    parts = request.data.split(f"--{boundary}".encode())
    fields = {
        part.split(b'name="')[1].split(b'"')[0].decode(): part.split(b"\r\n\r\n", 1)[1].removesuffix(b"\r\n")
        for part in parts[1:-1]
    }
    assert fields == {"model": b"asr", "language": b"auto", "stream": b"false", "file": b"RIFFwav"}
    assert parts[-1] == b"--\r\n"


def test_transcribe_yields_one_step_without_stages_per_recording(model, served, monkeypatch, tmp_path):
    accuracy = load_script(model, "accuracy")
    monkeypatch.setattr(accuracy.urllib.request, "urlopen", served.urlopen)
    served.transcripts = ["Hello world.", ""]

    with accuracy.Transcriber(tmp_path) as transcriber:
        steps = [list(transcriber.transcribe(np.zeros(1600, np.float32))) for _ in range(2)]

    assert served.deployments == [(str(tmp_path), "asr")] and served.stopped == 1
    # A recording the model gives no text for still yields its step, which accuracy scores as errors.
    assert [[step.text for step in recording] for recording in steps] == [["Hello world."], [""]]
    assert all(isinstance(step, Step) and step.stage_seconds == {} and step.seconds >= 0 for (step,) in steps)
    assert [request.full_url for request in served.requests] == [f"{transcriber.url}/v1/audio/transcriptions"] * 2


def test_a_recording_longer_than_the_window_stops_before_its_upload(model, served, monkeypatch, tmp_path):
    accuracy = load_script(model, "accuracy")
    monkeypatch.setattr(accuracy.urllib.request, "urlopen", served.urlopen)
    served.transcripts = ["Thirty seconds."]
    window = accuracy.WINDOW_SECONDS * 16000

    with accuracy.Transcriber(tmp_path) as transcriber:
        [step] = transcriber.transcribe(np.zeros(window, np.float32))
        with pytest.raises(ValueError, match="30.0 s is longer than the 30 s window"):
            list(transcriber.transcribe(np.zeros(window + 1, np.float32)))

    # The server would transcribe the first 30 s and drop the rest, so the longer recording is never sent.
    assert step.text == "Thirty seconds." and len(served.requests) == 1


def test_a_refused_request_stops_with_the_reason_the_server_gave(model, served, monkeypatch, tmp_path):
    import urllib.error

    accuracy = load_script(model, "accuracy")

    def refuse(request, timeout):
        body = io.BytesIO(b'{"error": "model asr is not loaded"}')
        raise urllib.error.HTTPError(request.full_url, 500, "Internal Server Error", {}, body)

    monkeypatch.setattr(accuracy.urllib.request, "urlopen", refuse)

    with accuracy.Transcriber(tmp_path) as transcriber, pytest.raises(RuntimeError, match="HTTP 500: .*is not loaded"):
        list(transcriber.transcribe(np.zeros(1600, np.float32)))
    assert served.stopped == 1


def test_both_scripts_of_a_model_match_the_other_whisper_models(model):
    """The three models differ only in the name their docstrings give."""
    name = {"whisper_small": "Whisper Small", "whisper_medium": "Whisper Medium"}.get(model, "Whisper Large v3 Turbo")
    for stage in ("performance", "accuracy"):
        script = (ROOT / "models" / model / "scripts" / f"{stage}.py").read_text(encoding="utf-8")
        reference = (ROOT / "models/whisper_small/scripts" / f"{stage}.py").read_text(encoding="utf-8")

        assert script.replace(name, "Whisper Small") == reference


def test_performance_measures_each_window_clip_as_one_step_and_reports_no_stages(
    model, served, speech_measurement_clock, write_silent_fleurs, monkeypatch, tmp_path, capsys
):
    performance = load_script(model, "performance")
    write_silent_fleurs(tmp_path / "dataset", {"3.wav": 9, "1.wav": 16, "2.wav": 15})
    deployment = tmp_path / "deployment"
    deployment.mkdir()

    def urlopen(request, timeout):
        # Each request takes 2 s on the measurement's clock.
        speech_measurement_clock.now += 2
        return served.urlopen(request, timeout)

    # The measurement's stand-in for PyNeat holds the telemetry, and the server joins it.
    monkeypatch.setattr(sys.modules["pyneat"], "genai", served.genai, raising=False)
    monkeypatch.setattr(performance.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("model_report.speech_transcript.time", speech_measurement_clock)
    # 1.wav fills a clip alone, because 2.wav would take it past 30 s, and 2.wav and 3.wav fill the second.
    monkeypatch.setattr(performance, "CLIP_COUNT", 2)
    # Two warm-up passes and two measured ones over the two clips, which hold 40 s.
    served.transcripts = ["First clip.", "Second clip."] * 4
    arguments = ["--deployment", str(deployment), "--dataset", f"fleurs-en-us-test={tmp_path / 'dataset'}"]
    monkeypatch.setattr(sys, "argv", ["performance.py", *arguments, "--output", str(tmp_path / "results")])

    performance.main()

    report = json.loads((tmp_path / "results/model-report.json").read_text(encoding="utf-8"))
    metrics = report["metrics"]
    # 40 s of audio in 4 s per pass, and each request is one step of 2 s.
    assert metrics["rtfx"] == pytest.approx(10) and metrics["latency_avg_ms"] == pytest.approx(2000)
    assert not {"feature_latency_ms", "encoder_latency_ms", "decoder_latency_ms", "throughput_fps"} & set(metrics)
    assert "One step is one whole clip" in report["workload"]
    assert "first step" not in report["workload"]
    assert report["components"]["model"]["execution_plan"]["status"] == "unavailable"
    timings = json.loads((tmp_path / "results/asr-timings.json").read_text(encoding="utf-8"))
    assert timings["first_step_seconds"] == [] and timings["step_seconds"] == [2, 2, 2, 2]
    assert timings["transcripts"] == {"1.wav": "First clip.", "2.wav+3.wav": "Second clip."}
    assert json.loads(capsys.readouterr().out)["rtfx"] == pytest.approx(10)


def test_accuracy_scores_each_recording_with_the_shared_scorer(
    model, served, write_silent_fleurs, monkeypatch, tmp_path, capsys
):
    accuracy = load_script(model, "accuracy")
    write_silent_fleurs(tmp_path / "dataset", {"b.wav": 1, "a.wav": 1})
    monkeypatch.setattr(accuracy.urllib.request, "urlopen", served.urlopen)
    reported = {}

    def from_accuracy(datasets):
        # The report writer reads PyNeat's version, which a host lacks, so the test takes what the script hands it.
        reported.update(datasets)
        return types.SimpleNamespace(save=lambda _: None, document={"datasets": datasets})

    monkeypatch.setattr(accuracy.model_report, "from_accuracy", from_accuracy)
    # Every reference is "Sentence.". The model hears a.wav right and gives no text for b.wav.
    served.transcripts = ["sentence", ""]
    arguments = ["--deployment", str(tmp_path), "--dataset", f"fleurs-en-us-test={tmp_path / 'dataset'}"]

    status = accuracy.main([*arguments, "--output", str(tmp_path)])

    result = reported["fleurs-en-us-test"]
    assert result["metrics"]["wer"] == pytest.approx(0.5)
    assert set(result["metrics"]) == {"wer", "wer_as_written", "cer"}
    assert (result["split"], result["evaluated_samples"], result["available_samples"]) == ("test", 2, 2)
    assert status == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["wer"] == 0.5

    served.transcripts = ["sentence"]
    assert accuracy.main([*arguments, "--output", str(tmp_path), "--limit", "1"]) == 0
    assert reported["fleurs-en-us-test"]["evaluated_samples"] == 1
