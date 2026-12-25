"""Tests for the scripts that run each Whisper model through Neat's GenAI server, on a host against a stand-in server.

The three Whisper models hold the same scripts. The DevKit checks their published results in each model's
tests/benchmark/, and tests/test_model_inputs.py checks the upload and the request the server receives.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml
from model_inputs import genai_transcription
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
def deployment(tmp_path) -> Path:
    """A deployment folder whose audio features hold Whisper's 30 s window at 16 kHz."""
    folder = tmp_path / "deployment"
    (folder / "devkit").mkdir(parents=True)
    features = {"chunk_length": 30, "n_samples": 480000, "sampling_rate": 16000}
    (folder / "devkit" / "preprocessor_config.json").write_text(json.dumps(features), encoding="utf-8")
    return folder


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
    monkeypatch.setattr(genai_transcription.urllib.request, "urlopen", urlopen)
    state.urlopen = urlopen
    return state


def test_transcribe_yields_one_step_without_stages_per_recording(model, served, deployment):
    accuracy = load_script(model, "accuracy")
    served.transcripts = ["Hello world.", ""]

    with accuracy.Transcriber(deployment) as transcriber:
        steps = [list(transcriber.transcribe(np.zeros(1600, np.float32))) for _ in range(2)]

    assert served.deployments == [(str(deployment), "asr")] and served.stopped == 1
    # A recording the model gives no text for still yields its step, which accuracy scores as errors.
    assert [[step.text for step in recording] for recording in steps] == [["Hello world."], [""]]
    assert all(isinstance(step, Step) and step.stage_seconds == {} and step.seconds >= 0 for (step,) in steps)
    endpoint = f"{transcriber.server.url}/v1/audio/transcriptions"
    assert [request.full_url for request in served.requests] == [endpoint] * 2
    # The server detects the language of each recording.
    assert all(b'name="language"\r\n\r\nauto\r\n' in request.data for request in served.requests)


def test_a_recording_longer_than_the_window_stops_before_its_upload(model, served, deployment):
    accuracy = load_script(model, "accuracy")
    served.transcripts = ["Thirty seconds."]
    window = 30 * 16000

    with accuracy.Transcriber(deployment) as transcriber:
        assert transcriber.window_seconds == 30
        [step] = transcriber.transcribe(np.zeros(window, np.float32))
        with pytest.raises(ValueError, match="30.0 s is longer than the 30 s window"):
            list(transcriber.transcribe(np.zeros(window + 1, np.float32)))

    # The server would transcribe the first 30 s and drop the rest, so the longer recording is never sent.
    assert step.text == "Thirty seconds." and len(served.requests) == 1


def test_the_window_is_the_one_the_deployment_s_audio_features_hold(model, served, deployment):
    accuracy = load_script(model, "accuracy")
    features = {"chunk_length": 10, "n_samples": 160000, "sampling_rate": 16000}
    (deployment / "devkit" / "preprocessor_config.json").write_text(json.dumps(features), encoding="utf-8")

    with accuracy.Transcriber(deployment) as transcriber, pytest.raises(ValueError, match="than the 10 s window"):
        list(transcriber.transcribe(np.zeros(160001, np.float32)))
    assert served.requests == []


def test_a_refused_request_stops_with_the_reason_the_server_gave(model, served, deployment, monkeypatch):
    import urllib.error

    accuracy = load_script(model, "accuracy")

    def refuse(request, timeout):
        body = io.BytesIO(b'{"error": "model asr is not loaded"}')
        raise urllib.error.HTTPError(request.full_url, 500, "Internal Server Error", {}, body)

    monkeypatch.setattr(genai_transcription.urllib.request, "urlopen", refuse)

    refused = pytest.raises(RuntimeError, match="HTTP 500: .*is not loaded")
    with accuracy.Transcriber(deployment) as transcriber, refused:
        list(transcriber.transcribe(np.zeros(1600, np.float32)))
    assert served.stopped == 1


def test_every_script_of_a_model_matches_the_other_whisper_models(model):
    """The three models differ only in the name and the folder their docstrings give."""
    name = {"whisper_small": "Whisper Small", "whisper_medium": "Whisper Medium"}.get(model, "Whisper Large v3 Turbo")
    for script in ("performance", "accuracy", "baseline_accuracy"):
        text = (ROOT / "models" / model / "scripts" / f"{script}.py").read_text(encoding="utf-8")
        reference = (ROOT / "models/whisper_small/scripts" / f"{script}.py").read_text(encoding="utf-8")

        assert text.replace(name, "Whisper Small").replace(model, "whisper_small") == reference


def test_performance_measures_each_window_clip_as_one_step_and_reports_no_stages(
    model, served, deployment, speech_measurement_clock, write_silent_fleurs, monkeypatch, tmp_path, capsys
):
    performance = load_script(model, "performance")
    write_silent_fleurs(tmp_path / "dataset", {"3.wav": 9, "1.wav": 16, "2.wav": 15})

    def urlopen(request, timeout):
        # Each request takes 2 s on the measurement's clock.
        speech_measurement_clock.now += 2
        return served.urlopen(request, timeout)

    # The measurement's stand-in for PyNeat holds the telemetry, and the server joins it.
    monkeypatch.setattr(sys.modules["pyneat"], "genai", served.genai, raising=False)
    monkeypatch.setattr(genai_transcription.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("model_report.speech_transcript.time", speech_measurement_clock)
    # 1.wav fills a clip alone, because 2.wav would take it past 30 s, and 2.wav and 3.wav fill the second.
    monkeypatch.setattr(performance, "CLIP_COUNT", 2)
    # Two warm-up passes and two measured ones over the two clips, which hold 40 s.
    served.transcripts = ["First clip.", "Second clip."] * 4
    arguments = ["--deployment", str(deployment), "--dataset", f"fleurs-ja-jp-test={tmp_path / 'dataset'}"]
    monkeypatch.setattr(sys, "argv", ["performance.py", *arguments, "--output", str(tmp_path / "results")])

    performance.main()

    report = json.loads((tmp_path / "results/model-report.json").read_text(encoding="utf-8"))
    metrics = report["metrics"]
    # 40 s of audio in 4 s per pass, and each request is one step of 2 s.
    assert metrics["rtfx"] == pytest.approx(10) and metrics["latency_avg_ms"] == pytest.approx(2000)
    assert not {"feature_latency_ms", "encoder_latency_ms", "decoder_latency_ms", "throughput_fps"} & set(metrics)
    assert "as fit in Whisper's 30 s window" in report["workload"]
    assert "One step is one whole clip" in report["workload"]
    assert "One pass transcribes all 2 of them, 40.000 s of audio" in report["workload"]
    assert "first step" not in report["workload"]
    assert report["components"]["model"]["execution_plan"]["status"] == "unavailable"
    timings = json.loads((tmp_path / "results/asr-timings.json").read_text(encoding="utf-8"))
    assert timings["first_step_seconds"] == [] and timings["step_seconds"] == [2, 2, 2, 2]
    assert timings["transcripts"] == {"1.wav": "First clip.", "2.wav+3.wav": "Second clip."}
    assert json.loads(capsys.readouterr().out)["rtfx"] == pytest.approx(10)


def test_accuracy_scores_each_recording_with_the_shared_scorer(
    model, served, deployment, write_silent_fleurs, monkeypatch, tmp_path, capsys
):
    accuracy = load_script(model, "accuracy")
    write_silent_fleurs(tmp_path / "dataset", {"b.wav": 1, "a.wav": 1})
    reported = {}

    def from_accuracy(datasets):
        # The report writer reads PyNeat's version, which a host lacks, so the test takes what the script hands it.
        reported.update(datasets)
        return types.SimpleNamespace(save=lambda _: None, document={"datasets": datasets})

    monkeypatch.setattr(accuracy.model_report, "from_accuracy", from_accuracy)
    # Every reference is "Sentence.". The model hears a.wav right and gives no text for b.wav.
    served.transcripts = ["sentence", ""]
    arguments = ["--deployment", str(deployment), "--dataset", f"fleurs-en-us-test={tmp_path / 'dataset'}"]

    status = accuracy.main([*arguments, "--output", str(tmp_path)])

    result = reported["fleurs-en-us-test"]
    assert result["metrics"]["wer"] == pytest.approx(0.5)
    assert set(result["metrics"]) == {"wer", "wer_as_written", "cer"}
    assert (result["split"], result["evaluated_samples"], result["available_samples"]) == ("test", 2, 2)
    assert status == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["fleurs-en-us-test"]["wer"] == 0.5

    served.transcripts = ["sentence"]
    assert accuracy.main([*arguments, "--output", str(tmp_path), "--limit", "1"]) == 0
    assert reported["fleurs-en-us-test"]["evaluated_samples"] == 1


def test_accuracy_scores_the_japanese_set_by_character_error_rate_alone(
    model, served, deployment, write_silent_fleurs, monkeypatch, tmp_path, capsys
):
    accuracy = load_script(model, "accuracy")
    write_silent_fleurs(tmp_path / "dataset", {"b.wav": 1, "a.wav": 1})
    # Replace the default English text with Japanese digits and kanji to exercise normalize_japanese.
    rows = [
        "5\ta.wav\t水の20%は\t水の20%は\tx\t16000\tMALE",
        "6\tb.wav\t今日は晴れ。\t今日は晴れ。\tx\t16000\tMALE",
    ]
    (tmp_path / "dataset/test.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    reported = {}

    def from_accuracy(datasets):
        reported.update(datasets)
        return types.SimpleNamespace(save=lambda _: None, document={"datasets": datasets})

    monkeypatch.setattr(accuracy.model_report, "from_accuracy", from_accuracy)
    # a.wav matches after spelling "20%" as "二十パーセント" (10 chars, 0 edits). b.wav differs by 2 of 5 chars.
    served.transcripts = ["水の二十パーセントは", "今日は雨"]
    arguments = ["--deployment", str(deployment), "--dataset", f"fleurs-ja-jp-test={tmp_path / 'dataset'}"]

    status = accuracy.main([*arguments, "--output", str(tmp_path)])

    result = reported["fleurs-ja-jp-test"]
    assert result["metrics"] == {"cer": pytest.approx(2 / 15)}
    assert (result["split"], result["evaluated_samples"], result["available_samples"]) == ("test", 2, 2)
    assert status == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["fleurs-ja-jp-test"] == {"cer": round(2 / 15, 4)}


def test_accuracy_scores_each_dataset_and_leaves_out_recordings_longer_than_the_window(
    model, served, deployment, write_silent_fleurs, write_librispeech, monkeypatch, tmp_path, capsys
):
    accuracy = load_script(model, "accuracy")
    write_silent_fleurs(tmp_path / "fleurs", {"b.wav": 1, "a.wav": 1})
    # The 31 s recording would lose its last second to the window, so it is left out.
    seconds = {"1-2-0001.wav": 31, "1-2-0000.wav": 1, "3-4-0000.wav": 2}
    recordings = {name: ("SENTENCE", np.zeros(length * 16000, "<i2")) for name, length in seconds.items()}
    write_librispeech(tmp_path / "librispeech", recordings)
    reported = {}

    def from_accuracy(datasets):
        reported.update(datasets)
        return types.SimpleNamespace(save=lambda _: None, document={"datasets": datasets})

    monkeypatch.setattr(accuracy.model_report, "from_accuracy", from_accuracy)
    # FLEURS first, as --dataset gives it, then the two LibriSpeech recordings that fit, in filename order.
    served.transcripts = ["sentence", "sentence", "sentence", ""]
    arguments = [
        "--deployment",
        str(deployment),
        "--dataset",
        f"fleurs-en-us-test={tmp_path / 'fleurs'}",
        "--dataset",
        f"librispeech-val={tmp_path / 'librispeech'}",
        "--output",
        str(tmp_path),
    ]

    # A limit above a dataset's size leaves the dataset whole.
    status = accuracy.main([*arguments, "--limit", "5"])

    assert status == 0 and list(reported) == ["fleurs-en-us-test", "librispeech-val"]
    fleurs, librispeech = reported.values()
    assert (fleurs["metrics"]["wer"], fleurs["evaluated_samples"]) == (0, 2)
    assert fleurs["details"]["longer_than_window"] == 0
    assert librispeech["metrics"]["wer"] == pytest.approx(0.5)
    assert (librispeech["split"], librispeech["evaluated_samples"]) == ("test-other", 2)
    assert librispeech["available_samples"] == 3
    assert librispeech["details"]["longer_than_window"] == 1
    assert len(served.requests) == 4
    printed = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert printed["librispeech-val"]["wer"] == 0.5 and printed["fleurs-en-us-test"]["wer"] == 0


@pytest.mark.parametrize(
    ("datasets", "message"),
    [
        (["librispeech-test-clean=d"], "--dataset must be <name>=<directory> with a name among fleurs-en-us-test, "),
        (["fleurs-en-us-test"], "--dataset must be <name>=<directory>"),
        (["fleurs-en-us-test=a", "fleurs-en-us-test=b"], "--dataset names fleurs-en-us-test twice"),
    ],
)
def test_accuracy_takes_each_declared_dataset_once(model, deployment, tmp_path, capsys, datasets, message):
    accuracy = load_script(model, "accuracy")
    arguments = ["--deployment", str(deployment), "--output", str(tmp_path)]
    for dataset in datasets:
        arguments += ["--dataset", dataset]

    with pytest.raises(SystemExit):
        accuracy.main(arguments)

    assert message in capsys.readouterr().err


def test_accuracy_refuses_a_cap_below_one_before_loading(model, deployment, tmp_path, capsys):
    accuracy = load_script(model, "accuracy")
    arguments = [
        "--deployment",
        str(deployment),
        "--dataset",
        f"fleurs-en-us-test={tmp_path}",
        "--output",
        str(tmp_path),
        "--limit",
        "0",
    ]

    with pytest.raises(SystemExit):
        accuracy.main(arguments)

    assert "--limit must be at least 1" in capsys.readouterr().err


class _Device:
    """A stand-in tensor or model that records the device it moves to."""

    def __init__(self, name, moves):
        self.name, self.moves = name, moves

    def to(self, device):
        self.moves.append((self.name, device))
        return self


@pytest.mark.parametrize("cuda", [True, False], ids=["cuda", "cpu"])
def test_baseline_uses_openai_decoding_options_in_fp32_and_enforces_the_window(
    load_script, monkeypatch, tmp_path, cuda
):
    baseline = load_script("baseline_accuracy")
    calls = types.SimpleNamespace(seeds=[], generate=[], decoded=[], moves=[])

    class InferenceMode:
        def __enter__(self):
            return None

        def __exit__(self, *_):
            pass

    class FeatureExtractor:
        n_samples = 480000
        sampling_rate = 16000

        @classmethod
        def from_pretrained(cls, _checkpoint):
            return cls()

        def __call__(self, audio, sampling_rate, return_tensors):
            assert sampling_rate == 16000 and return_tensors == "pt"
            return types.SimpleNamespace(input_features=_Device("features", calls.moves))

    class Tokenizer:
        @classmethod
        def from_pretrained(cls, _checkpoint):
            return cls()

        def decode(self, tokens, skip_special_tokens):
            calls.decoded.append((tokens, skip_special_tokens))
            return "  Hello world.  "

    class WhisperModel(_Device):
        @classmethod
        def from_pretrained(cls, _checkpoint, dtype):
            assert dtype == "float32"
            return cls("model", calls.moves)

        def eval(self):
            return self

        def generate(self, features, **kwargs):
            calls.generate.append((features.name, kwargs))
            return [[1, 2, 3]]

    backends = types.SimpleNamespace(
        cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=True)),
        cudnn=types.SimpleNamespace(allow_tf32=True),
    )
    torch_stub = types.SimpleNamespace(
        float32="float32",
        backends=backends,
        cuda=types.SimpleNamespace(is_available=lambda: cuda),
        inference_mode=InferenceMode,
        manual_seed=lambda seed: calls.seeds.append(seed),
    )
    transformers_stub = types.SimpleNamespace(
        AutoTokenizer=Tokenizer,
        WhisperFeatureExtractor=FeatureExtractor,
        WhisperForConditionalGeneration=WhisperModel,
    )
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "transformers", transformers_stub)

    with baseline.FP32Transcriber(tmp_path) as transcriber:
        [step] = transcriber.transcribe(np.zeros(1600, np.float32))
        with pytest.raises(ValueError, match="30.0 s is longer than the 30 s window"):
            list(transcriber.transcribe(np.zeros(480001, np.float32)))

    device = "cuda" if cuda else "cpu"
    assert transcriber.device == device
    # TF32 stays off on a GPU, so the FP32 checkpoint runs at full precision.
    assert backends.cuda.matmul.allow_tf32 is not cuda and backends.cudnn.allow_tf32 is not cuda
    assert calls.moves == [("model", device), ("features", device)]
    assert calls.seeds == [0]
    assert calls.generate == [("features", baseline.DECODE_OPTIONS)]
    assert calls.decoded == [([1, 2, 3], True)]
    assert step.text == "Hello world." and step.stage_seconds == {}


def test_baseline_reproduces_the_published_reference_entries_apart_from_scores(model, load_script):
    """model.yaml's entries are the ones the script writes for the published selection, gated: all 647 FLEURS English
    recordings, LibriSpeech's seeded 650, which all fit the window, and all 650 FLEURS Japanese recordings. model.yaml
    leaves out a dataset's entry where the DevKit scores past the gate's 8% from it, rather than showing it ungated."""
    baseline = load_script("baseline_accuracy")
    published = yaml.safe_load((ROOT / "models" / model / "model.yaml").read_text(encoding="utf-8"))
    pins = {f"{pin['id']}-{pin['variant']}": pin for pin in published["accuracy"]["datasets"]}
    names = {pin["id"]: name for name, pin in pins.items()}
    selections = {
        "fleurs-en-us-test": ("test", 647, 647, 0),
        "librispeech-val": ("test-other", 2939, 650, 0),
        "fleurs-ja-jp-test": ("test", 650, 650, 0),
    }

    assert published["reference_metrics"]
    for reference in published["reference_metrics"]:
        name = names[reference["dataset"]["id"]]
        split, available, selected, left_out = selections[name]
        entry = {
            "split": split,
            "metrics": reference["metrics"],
            "available_samples": available,
            "evaluated_samples": selected - left_out,
            "details": {"longer_than_window": left_out},
        }
        written = baseline.reference_entry(name, pins[name], entry, selected, 30.0)
        assert "accuracy_gate" not in reference
        assert written == reference

    japanese_entry = {
        "split": "test",
        "metrics": {"cer": 0.05},
        "available_samples": 650,
        "evaluated_samples": 650,
        "details": {"longer_than_window": 0},
    }
    written_japanese = baseline.reference_entry(
        "fleurs-ja-jp-test", {"id": "fleurs-ja-jp", "variant": "test"}, japanese_entry, 650, 30.0
    )
    assert "Japanese normalization" in written_japanese["conditions"]
    assert "accuracy_gate" not in written_japanese


@pytest.fixture
def baseline_run(model, load_script, monkeypatch, write_silent_fleurs, write_librispeech, tmp_path):
    """The baseline script with a stand-in checkpoint and transcriber over the model's declared datasets."""
    baseline = load_script("baseline_accuracy")
    published = yaml.safe_load((ROOT / "models" / model / "model.yaml").read_text(encoding="utf-8"))
    declared = [f"{pin['id']}-{pin['variant']}" for pin in published["accuracy"]["datasets"]]
    write_silent_fleurs(tmp_path / "fleurs", {"b.wav": 1, "a.wav": 1})
    # The 31 s recording would lose its last second to the window, so it is left out.
    seconds = {"1-2-0001.wav": 31, "1-2-0000.wav": 1, "3-4-0000.wav": 2}
    write_librispeech(
        tmp_path / "librispeech",
        {name: ("SENTENCE", np.zeros(length * 16000, "<i2")) for name, length in seconds.items()},
    )
    paths = {
        "fleurs-en-us-test": tmp_path / "fleurs",
        "fleurs-ja-jp-test": tmp_path / "fleurs",
        "librispeech-val": tmp_path / "librispeech",
    }
    state = types.SimpleNamespace(transcripts=[], heard=[], declared=declared)

    class Transcriber:
        window_seconds = 30.0
        device = "cpu"

        def __init__(self, checkpoint):
            assert checkpoint == tmp_path / "checkpoint"

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def transcribe(self, audio):
            state.heard.append(len(audio))
            yield Step(text=state.transcripts.pop(0), seconds=0.0, stage_seconds={})

    monkeypatch.setattr(baseline, "FP32Transcriber", Transcriber)
    source = {"identity": "set", "files": {"config.json": "0" * 64}}
    monkeypatch.setattr(baseline, "fetch_checkpoint", lambda: (tmp_path / "checkpoint", source))
    arguments = [arg for name in declared for arg in ("--dataset", f"{name}={paths[name]}")]
    arguments.extend(["--output", str(tmp_path / "reference")])
    return baseline, state, arguments, tmp_path / "reference"


def test_baseline_writes_aggregate_reference_scores(baseline_run, capsys):
    baseline, state, arguments, output = baseline_run
    # Two recordings per declared dataset: exact match on FLEURS, one missed on LibriSpeech.
    for name in state.declared:
        state.transcripts.extend(["sentence", ""] if name == "librispeech-val" else ["sentence", "sentence"])

    assert baseline.main(arguments) == 0

    report = json.loads((output / "reference.json").read_text(encoding="utf-8"))
    proposal = yaml.safe_load((output / "reference-metrics.yaml").read_text(encoding="utf-8"))
    assert proposal == {"reference_metrics": report["reference_metrics"]}
    by_dataset = {entry["dataset"]["id"]: entry for entry in report["reference_metrics"]}
    for entry in report["reference_metrics"]:
        assert (entry["origin"], entry["script"]) == ("baseline", "scripts/baseline_accuracy.py")
        assert "accuracy_gate" not in entry
    first = state.declared[0]
    first_id = "fleurs-ja-jp" if first == "fleurs-ja-jp-test" else "fleurs"
    assert by_dataset[first_id]["dataset"] == {"id": first_id, "split": "test"}
    assert f"the 2 recordings of the {first} dataset;" in by_dataset[first_id]["conditions"]
    if first_id == "fleurs-ja-jp":
        assert by_dataset[first_id]["metrics"] == {"cer": 0}
    else:
        assert by_dataset[first_id]["metrics"]["wer"] == 0
    if "librispeech-val" in state.declared:
        librispeech = by_dataset["librispeech"]
        assert librispeech["dataset"] == {"id": "librispeech", "split": "test-other"}
        assert librispeech["metrics"]["wer"] == pytest.approx(0.5)
        assert (
            "the 2 recordings of the librispeech-val dataset's 3 that fit the window, leaving out the 1 longer one;"
            in librispeech["conditions"]
        )
        details = report["datasets"]["librispeech-val"]
        assert (details["available_samples"], details["selected_samples"], details["evaluated_samples"]) == (3, 3, 2)
    assert report["checkpoint"]["identity"] == "set" and report["device"] == "cpu"
    # Aggregate scores only: no transcript reaches the reference files.
    assert "transcript" not in json.dumps(report)
    assert yaml.safe_load(capsys.readouterr().out) == proposal


def test_baseline_validation_transcribes_one_selected_recording_per_dataset_and_writes_nothing(baseline_run):
    baseline, state, arguments, output = baseline_run
    state.transcripts = ["sentence"] * len(state.declared)

    assert baseline.main([*arguments, "--validate-only"]) == 0

    # One 1 s recording per declared dataset (the 31 s 1-2-0001.wav is left out as accuracy.score leaves it out).
    assert state.heard == [16000] * len(state.declared) and not output.exists()


def test_baseline_refuses_to_overwrite_reference_scores(baseline_run, capsys):
    baseline, _, arguments, output = baseline_run
    output.mkdir()
    (output / "reference.json").write_text("{}", encoding="utf-8")

    with pytest.raises(SystemExit):
        baseline.main(arguments)

    assert "already exists" in capsys.readouterr().err
