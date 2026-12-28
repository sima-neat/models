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


def test_performance_records_each_components_execution_plan(performance: dict[str, Any]) -> None:
    assert performance["scope"] == "components" and "metrics" not in performance
    assert set(performance["components"]) == {"image_encoder", "text_encoder"}
    for item in performance["components"].values():
        assert item["workload"].count("Not timed:") == 1
        plan = item["execution_plan"]
        assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
        assert plan["nodes"] and plan["edges"]


def test_image_encoder_execution_plan_takes_the_prepared_image(performance: dict[str, Any]) -> None:
    edges = performance["components"]["image_encoder"]["execution_plan"]["edges"]
    shapes = [tensor.get("shape", []) for edge in edges for tensor in edge.get("tensors", [])]
    assert any(shape[-3:] == [224, 224, 3] for shape in shapes)
    assert [1, 720, 1280, 3] not in shapes


def test_mla_stats_collected(performance: dict[str, Any]) -> None:
    for component_id, item in performance["components"].items():
        layer_stats, stage_stats = item["mla_layer_stats"], item["mla_stage_stats"]
        assert (layer_stats["status"], stage_stats["status"]) == ("ok", "ok"), component_id
        assert any(layer["latency_us"] > 0 for layer in layer_stats["layers"]), component_id
        assert stage_stats["stages"], component_id


class _Saved(SimpleNamespace):
    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(vars(self)), encoding="utf-8")


@pytest.fixture
def arguments(tmp_path: Path) -> list[str]:
    """A one-image ImageNet split, and compile output with each MPK in its component folder."""
    cv2 = pytest.importorskip("cv2")
    images = tmp_path / "imagenet/val2012"
    images.mkdir(parents=True)
    assert cv2.imwrite(str(images / "ILSVRC2012_val_00000001.JPEG"), np.full((480, 640, 3), 200, np.uint8))
    arguments = ["--dataset", f"imagenet-2012-val={tmp_path / 'imagenet'}", "--output", str(tmp_path / "report")]
    for role in ("image_encoder", "text_encoder"):
        mpk = tmp_path / "compiled" / role / f"siglip2_vit_b_16_w16a16_{role}_mpk.tar.gz"
        mpk.parent.mkdir(parents=True)
        mpk.touch()
        arguments += ["--mpk", f"{role}={mpk}"]
    (tmp_path / "compiled/text_encoder/tokenizer.json").touch()
    return arguments


@pytest.mark.parametrize("image_encoder", ["works", "fails"])
def test_core_times_each_encoder_alone_on_its_real_prepared_input(
    tmp_path, load_script, monkeypatch, arguments, image_encoder
):
    fixture = Path(__file__).resolve().parents[4] / "tests/fixtures/core-benchmark-report.json"
    core_report = json.loads(fixture.read_text(encoding="utf-8"))
    core_fps = {"image_encoder": 100.0, "text_encoder": 200.0}
    events, frames, core_options = [], [], {}
    pyneat = MagicMock(__version__="0.6.2", BenchmarkOptions=SimpleNamespace)
    pyneat.build_info.return_value = {}
    pyneat.Tensor.from_numpy.side_effect = lambda value, **kwargs: value

    def model(path, options):
        role = "text_encoder" if "text_encoder" in Path(path).name else "image_encoder"

        def benchmark(options):
            # Core reads the archive while it measures.
            assert Path(path).is_file()
            events.append(f"benchmark {role}")
            core_options[role] = options
            return _Saved(**{**core_report, "fps": core_fps[role]})

        component = MagicMock()
        component.benchmark.side_effect = benchmark
        component.execution_plan.return_value.to_json.return_value = json.dumps({"model": role})
        return component

    pyneat.Model.side_effect = model
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    performance = load_script("performance")

    # test_accuracy.py covers what the class's methods do.
    encoders = performance.Siglip2VitB16
    embedding = np.eye(1, encoders.EMBEDDING_SIZE, dtype=np.float32)

    def encode_image(self, image):
        events.append("image")
        frames.append(image)
        if image_encoder == "fails":
            raise RuntimeError("image encoder failed")
        return embedding[0]

    def encode_text(self, prompts):
        assert prompts == [performance.TEXT_PROMPT]
        events.append("text")
        return embedding

    for name, stand_in in {
        "_load_tokenizer": lambda self, path: None,
        "_load_token_table": lambda self, path: None,
        "text_inputs": lambda self, prompt: [prompt],
        "encode_image": encode_image,
        "encode_text": encode_text,
        "close": lambda self: events.append("close"),
    }.items():
        monkeypatch.setattr(encoders, name, stand_in)

    if image_encoder == "fails":
        with pytest.raises(RuntimeError, match="image encoder failed"):
            performance.main(arguments)
        assert events == ["text", "image", "close"] and not (tmp_path / "report").exists()
        return

    performance.main(arguments)

    # Both encoders are checked and their runners released before Core times either one.
    assert events == ["text", "image", "close", "benchmark image_encoder", "benchmark text_encoder"]
    assert [frame.shape for frame in frames] == [(720, 1280, 3)]
    for options in core_options.values():
        assert (options.num_samples, options.min_duration_ms) == (1_000, 60_000)
        assert options.include_mla_layer_stats and options.include_mla_stage_stats
    (image_input,), (text_input,) = core_options["image_encoder"].inputs, core_options["text_encoder"].inputs
    np.testing.assert_array_equal(image_input, encoders.prepare_image(frames[0]))
    assert text_input == performance.TEXT_PROMPT

    report = json.loads((tmp_path / "report/model-report.json").read_text(encoding="utf-8"))
    assert report["scope"] == "components" and "metrics" not in report
    assert set(report["components"]) == {"image_encoder", "text_encoder"}
    for role, component in report["components"].items():
        assert component["metrics"]["throughput_fps"] == core_fps[role]
        assert component["telemetry"] == core_report["telemetry"]
        assert component["mla_layer_stats"] == core_report["mla_layer_stats"]
        assert component["mla_stage_stats"] == core_report["mla_stage_stats"]
        assert component["execution_plan"] == {"model": role}
    workload = report["components"]["image_encoder"]["workload"]
    assert "imagenet-2012-val ILSVRC2012_val_00000001.JPEG in a 1280x720 RGB frame" in workload
