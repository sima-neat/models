from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_measures_each_component_alone(performance: dict[str, Any]) -> None:
    assert performance["scope"] == "components" and "metrics" not in performance
    assert set(performance["components"]) == {"text_encoder", "image_model"}
    for item in performance["components"].values():
        assert item["workload"].count("Not timed:") == 1
        plan = item["execution_plan"]
        assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
        assert plan["nodes"] and plan["edges"]


def test_image_model_execution_plan_takes_the_prepared_pixels(performance: dict[str, Any]) -> None:
    edges = performance["components"]["image_model"]["execution_plan"]["edges"]
    assert [1008, 1008, 3] in [tensor["shape"][-3:] for edge in edges for tensor in edge["tensors"]]


def test_mla_stats_collected(performance: dict[str, Any]) -> None:
    for component_id, item in performance["components"].items():
        layer_stats, stage_stats = item["mla_layer_stats"], item["mla_stage_stats"]
        assert (layer_stats["status"], stage_stats["status"]) == ("ok", "ok"), component_id
        assert any(layer["latency_us"] > 0 for layer in layer_stats["layers"]), component_id
        assert stage_stats["stages"], component_id


class _Saved(SimpleNamespace):
    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(vars(self)), encoding="utf-8")


def test_core_times_each_component_alone_on_its_real_prepared_input(tmp_path, load_script, monkeypatch) -> None:
    cv2 = pytest.importorskip("cv2")
    images = tmp_path / "coco/val2017"
    images.mkdir(parents=True)
    assert cv2.imwrite(str(images / "000000000139.jpg"), np.full((480, 640, 3), 200, np.uint8))
    arguments = ["--dataset", f"coco-2017-val={tmp_path / 'coco'}", "--output", str(tmp_path / "report")]
    for role in ("text_encoder", "image_model"):
        mpk = tmp_path / "compiled" / role / f"efficientsam3_repvit_m_w16a16_{role}_mpk.tar.gz"
        mpk.parent.mkdir(parents=True)
        mpk.touch()
        arguments += ["--mpk", f"{role}={mpk}"]
    (tmp_path / "compiled/tokenizer").mkdir()
    (tmp_path / "compiled/tokenizer/tokenizer.json").touch()

    fixture = Path(__file__).resolve().parents[4] / "tests/fixtures/core-benchmark-report.json"
    core_report = json.loads(fixture.read_text(encoding="utf-8"))
    core_fps = {"text_encoder": 70.0, "image_model": 10.0}
    events, inputs = [], {}
    pyneat = MagicMock(__version__="0.6.2", BenchmarkOptions=SimpleNamespace)
    pyneat.build_info.return_value = {}
    pyneat.Tensor.from_numpy.side_effect = lambda value, **kwargs: value

    def model(path, options):
        role = "text_encoder" if "text_encoder" in Path(path).name else "image_model"

        def benchmark(options):
            assert Path(path).is_file()
            assert (options.num_samples, options.min_duration_ms) == (1_000, 60_000)
            events.append(f"benchmark {role}")
            inputs[role] = options.inputs
            return _Saved(**{**core_report, "fps": core_fps[role]})

        component = MagicMock()
        component.benchmark.side_effect = benchmark
        component.execution_plan.return_value.to_json.return_value = json.dumps({"model": role})
        return component

    pyneat.Model.side_effect = model
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    script = load_script("performance")
    embedding = script.PromptEmbedding("person", np.ones((1, 17, 256), np.float32))
    frames = []
    for name, stand_in in {
        "_load_tokenizer": lambda self, path: None,
        "tokenize": lambda self, prompt: [49406, 2533, 49407],
        "encode_prompt": lambda self, prompt: events.append("encode") or embedding,
        "infer": lambda self, frame, prompt: events.append("infer") or frames.append(frame),
        "close": lambda self: events.append("close"),
    }.items():
        monkeypatch.setattr(script.Efficientsam3RepvitM, name, stand_in)

    script.main(arguments)

    # Both components are checked and their runners released before Core times either one.
    assert events == ["encode", "infer", "close", "benchmark text_encoder", "benchmark image_model"]
    assert [frame.shape for frame in frames] == [(720, 1280, 3)]
    (token_rows,), (pixels, text) = inputs["text_encoder"], inputs["image_model"]
    assert token_rows[0].argmax(axis=1)[:3].tolist() == [49406, 2533, 49407]
    np.testing.assert_array_equal(pixels, script.Efficientsam3RepvitM.prepare_image(frames[0]))
    np.testing.assert_array_equal(text, embedding.text)

    report = json.loads((tmp_path / "report/model-report.json").read_text(encoding="utf-8"))
    assert report["scope"] == "components" and "metrics" not in report
    measured = {role: item["metrics"]["throughput_fps"] for role, item in report["components"].items()}
    assert measured == core_fps
    assert "coco-2017-val 000000000139.jpg in a 1280x720" in report["components"]["image_model"]["workload"]
