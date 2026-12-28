"""Check Cohere clip timing, profiling inputs and the published performance report."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
from model_registry.model_tests import measured_shortfalls
from model_report import speech_transcript

# The clip of the w8a16 build profile, as runtime_config.json gives it.
CONFIG = {"sample_rate": 16_000, "hop_length": 160, "mel_frames": 3500}


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_transcribes_faster_than_real_time(performance: dict[str, Any]) -> None:
    assert performance["metrics"]["rtfx"] > 1


def test_performance_records_the_execution_plan_the_browser_draws(performance: dict[str, Any]) -> None:
    assert set(performance["components"]) == {"model"}
    plan = performance["components"]["model"]["execution_plan"]
    assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
    assert plan["nodes"] and plan["edges"]


def test_mla_stats_collected(performance: dict[str, Any]) -> None:
    component = performance["components"]["model"]
    layer_stats, stage_stats = component["mla_layer_stats"], component["mla_stage_stats"]
    assert (layer_stats["status"], stage_stats["status"]) == ("ok", "ok")
    assert any(layer["latency_us"] > 0 for layer in layer_stats["layers"])
    assert stage_stats["stages"]


def test_performance_times_requests_that_fill_the_clip_with_the_shared_speech_measurement(
    load_script, speech_measurement_clock, write_silent_fleurs, monkeypatch, tmp_path, capsys
):
    benchmark = load_script("performance")
    write_silent_fleurs(tmp_path / "dataset", {"3.wav": 9, "1.wav": 16, "2.wav": 15})
    (tmp_path / "runtime_config.json").write_text("{}")
    mpk = tmp_path / "encoder_mpk.tar.gz"
    mpk.write_bytes(b"encoder")
    resources = tmp_path / "resources"
    (resources / "licenses").mkdir(parents=True)
    heard = []
    stats = ({"status": "ok", "layers": [{"latency_us": 1}]}, {"status": "ok", "stages": [{"latency_us": 2}]})
    plan = {"schema": "sima.neat.execution_plan"}

    class Transcriber(benchmark.CohereTranscribe_2_0_Nano):
        def __init__(self, model_package_dir):
            assert (model_package_dir / "model/runtime_config.json").samefile(tmp_path / "runtime_config.json")
            self.config = CONFIG
            self.model = SimpleNamespace(execution_plan=lambda: SimpleNamespace(to_json=lambda: json.dumps(plan)))
            self.runner = None

        def transcribe(self, audio, *, language, on_stage_end):
            assert language == "en"
            heard.append(len(audio) // 16_000)
            self.runner = Mock()
            # Each request takes half its audio duration, one quarter of that in the encoder.
            seconds = len(audio) / 16_000 / 2
            on_stage_end("features")
            speech_measurement_clock.now += seconds / 4
            on_stage_end("encoder")
            speech_measurement_clock.now += seconds * 3 / 4
            yield "Full transcript"

    def profile(transcriber, audio):
        assert transcriber.runner is None
        assert len(audio) == 31 * 16_000
        return stats

    monkeypatch.setattr(benchmark, "CohereTranscribe_2_0_Nano", Transcriber)
    monkeypatch.setattr(benchmark, "measure_mla_stats", profile)
    monkeypatch.setattr(benchmark, "CLIP_COUNT", 2)
    monkeypatch.setattr(speech_transcript, "time", speech_measurement_clock)
    arguments = [
        "--mpk",
        str(mpk),
        "--resources",
        str(resources),
        "--dataset",
        f"fleurs-en-us-test={tmp_path / 'dataset'}",
        "--output",
        str(tmp_path / "results"),
    ]

    benchmark.main(arguments)

    # 1.wav and 2.wav fill one 35 s clip, and 3.wav would pass it, so it starts the second: two warm-up passes and
    # two measured ones.
    assert heard == [31, 9] * 4
    report = json.loads((tmp_path / "results/model-report.json").read_text(encoding="utf-8"))
    metrics = report["metrics"]
    # Each request's one clip counts toward the latencies: 15.5 s and 4.5 s.
    assert metrics["rtfx"] == 2 and metrics["latency_avg_ms"] == 10_000
    assert [metrics[f"{stage}_latency_ms"] for stage in ("feature", "encoder", "decoder")] == [0, 2500, 7500]
    assert "throughput_fps" not in metrics
    workload = report["workload"]
    assert "2 requests" in workload and "consecutive fleurs-en-us-test recordings" in workload
    assert "35 s" in workload and "en prompt" in workload and "Not timed: reading" in workload
    assert report["components"]["model"] == {
        "execution_plan": plan,
        "mla_layer_stats": stats[0],
        "mla_stage_stats": stats[1],
    }
    timings = json.loads((tmp_path / "results/asr-timings.json").read_text(encoding="utf-8"))
    assert timings["transcripts"] == {"1.wav+2.wav": "Full transcript", "3.wav": "Full transcript"}
    assert json.loads(capsys.readouterr().out)["rtfx"] == 2


def test_mla_stats_keep_cores_layers_and_stages(load_script, monkeypatch):
    benchmark = load_script("performance")
    audio = np.arange(16_000, dtype=np.float32)
    tensors = [object(), object(), object()]
    transcriber = Mock()
    transcriber.encoder_tensors.return_value = tensors
    transcriber.model.benchmark.return_value = SimpleNamespace(
        mla_layer_stats=SimpleNamespace(
            status="ok", layers=[SimpleNamespace(stage_index=1, name="conv", latency_us=7.0)]
        ),
        mla_stage_stats=SimpleNamespace(status="ok", stages=[SimpleNamespace(stage_index=1, latency_us=9.0)]),
    )
    monkeypatch.setattr(benchmark, "pyneat", SimpleNamespace(BenchmarkOptions=SimpleNamespace))

    layer_stats, stage_stats = benchmark.measure_mla_stats(transcriber, audio)

    transcriber.encoder_tensors.assert_called_once_with(audio)
    (options,) = transcriber.model.benchmark.call_args.args
    assert options.inputs == tensors
    assert options.include_mla_layer_stats and options.include_mla_stage_stats
    assert layer_stats == {"status": "ok", "layers": [{"stage_index": 1, "name": "conv", "latency_us": 7.0}]}
    assert stage_stats == {"status": "ok", "stages": [{"stage_index": 1, "latency_us": 9.0}]}
