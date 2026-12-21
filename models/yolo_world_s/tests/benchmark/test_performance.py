from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls
from model_report import pipeline

TEXT_INPUTS = {"token_embeddings": (1, 77, 512), "eos_selector": (1, 96, 1)}
DETECTOR_INPUTS = {"images": (640, 640, 3), "text_embeddings": (80, 512), "prompt_mask": (80,)}


def test_performance_keeps_encoder_and_detector_separate(performance, model_dir: Path, build_profile):
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []
    assert performance["scope"] == "components"
    assert "metrics" not in performance
    assert set(performance["components"]) == {"text_encoder", "detector"}
    for component in performance["components"].values():
        assert component["metrics"]["throughput_fps"] > 0
        plan = component["execution_plan"]
        assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
        assert plan["nodes"] and plan["edges"]
        assert component["mla_layer_stats"]["status"] == "ok"
        assert component["mla_stage_stats"]["status"] == "ok"


class _Saved(SimpleNamespace):
    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(vars(self)), encoding="utf-8")


class _Tokenizer:
    """CLIP-like IDs: start, one ID per word, end-of-text, padded with end-of-text to 77."""

    def no_truncation(self) -> None:
        pass

    def enable_padding(self, **kwargs) -> None:
        pass

    def encode(self, name: str) -> SimpleNamespace:
        ids = [49406, *(1000 + len(word) for word in name.split()), 49407]
        return SimpleNamespace(ids=ids + [49407] * (77 - len(ids)))


def _archive(path: Path, inputs: dict[str, tuple[int, ...]]) -> Path:
    manifest = json.dumps({"input_nodes": [{"name": name} for name in inputs]}).encode()
    path.parent.mkdir(parents=True)
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo("component/model_mpk.json")
        info.size = len(manifest)
        archive.addfile(info, io.BytesIO(manifest))
    return path


@pytest.fixture
def arguments(tmp_path: Path) -> list[str]:
    """A one-image COCO split and compile output: each component in its own folder, prompt_assets beside them."""
    cv2 = pytest.importorskip("cv2")
    dataset = tmp_path / "coco"
    (dataset / "annotations").mkdir(parents=True)
    categories = [{"id": index, "name": f"class {index}"} for index in range(80, 0, -1)]
    images = [{"id": 1, "file_name": "1.png"}]
    (dataset / "annotations/instances_val2017.json").write_text(
        json.dumps({"categories": categories, "images": images})
    )
    (dataset / "val2017").mkdir()
    assert cv2.imwrite(str(dataset / "val2017/1.png"), np.full((360, 640, 3), 255, np.uint8))

    compiled = tmp_path / "compiled"
    build = "yolo_world_s_w16a16_w8a8_mixed"
    text_encoder = _archive(compiled / f"text_encoder/{build}_text_encoder_mpk.tar.gz", TEXT_INPUTS)
    detector = _archive(compiled / f"detector/{build}_detector_mpk.tar.gz", DETECTOR_INPUTS)
    assets = compiled / "prompt_assets"
    assets.mkdir()
    (assets / "tokenizer.json").write_text("{}")
    # Sparse on disk: the real loader reads a full-size table without 96 MiB of fixture values.
    np.lib.format.open_memmap(assets / "token_embedding_table.npy", mode="w+", dtype=np.float32, shape=(49408, 512))

    mpks = ["--mpk", f"text_encoder={text_encoder}", "--mpk", f"detector={detector}"]
    return [*mpks, "--dataset", f"coco-2017-val={dataset}", "--output", str(tmp_path / "report")]


@pytest.mark.parametrize("prediction", ["passes", "times_out"])
def test_each_component_is_timed_alone_from_its_own_input_to_its_result(
    tmp_path, load_script, monkeypatch, arguments, prediction
):
    """A detector sample is infer() on the 720p frame, and a text sample one prompt to its vector, on one runner.

    A failed first prediction stops the stage before any timing.
    """
    fixture = Path(__file__).resolve().parents[4] / "tests/fixtures/core-benchmark-report.json"
    core_report = json.loads(fixture.read_text(encoding="utf-8"))
    events, detector_inputs, tokenized = [], [], []
    pyneat = MagicMock(__version__="0.6.2", BenchmarkOptions=SimpleNamespace, BenchmarkReport=_Saved)
    pyneat.build_info.return_value = {}
    pyneat.Tensor.from_numpy.side_effect = lambda value, **kwargs: value
    pyneat.TelemetryMonitor.return_value.start.side_effect = lambda: events.append("telemetry")
    pyneat.TelemetryMonitor.return_value.stop.side_effect = lambda: _Saved(**core_report["telemetry"])
    pyneat.decode_bbox.side_effect = lambda outputs, strict: [
        SimpleNamespace(to_numpy=lambda copy: np.array([[0, 140, 640, 500, 0.5, 0]], np.float32))
    ]

    def model(path, options):
        role = "text_encoder" if "text_encoder" in Path(path).name else "detector"
        shapes = TEXT_INPUTS if role == "text_encoder" else DETECTOR_INPUTS

        def run(tensors, timeout_ms):
            events.append(role)
            if role == "text_encoder":
                return [SimpleNamespace(to_numpy=lambda copy: np.eye(512)[0])]
            if prediction == "times_out":
                raise TimeoutError("detector timed out")
            detector_inputs.append(tensors)
            return tensors

        def benchmark(options):
            # Core reads the archive while it measures.
            assert Path(path).is_file()
            events.append(f"benchmark {role}")
            if role == "detector":
                detector_inputs.append(options.inputs)
            return _Saved(**core_report)

        component = MagicMock()
        component.input_specs.return_value = [SimpleNamespace(shape=shape) for shape in shapes.values()]
        component.build.return_value.run.side_effect = run
        component.build.return_value.close.side_effect = lambda: events.append(f"close {role}")
        component.benchmark.side_effect = benchmark
        component.execution_plan.return_value.to_json.return_value = json.dumps({"model": role})
        return component

    pyneat.Model.side_effect = model
    tokenizer = _Tokenizer()
    encode = tokenizer.encode
    tokenizer.encode = lambda name: tokenized.append(name) or encode(name)
    tokenizers = SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda path: tokenizer))
    monkeypatch.setitem(sys.modules, "tokenizers", tokenizers)
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    monkeypatch.setattr(pipeline, "WARMUP_PREDICTIONS", 1)
    monkeypatch.setattr(pipeline, "MIN_PREDICTIONS", 2)
    monkeypatch.setattr(pipeline, "MIN_PASS_SECONDS", 0)
    performance = load_script("performance")
    encoding = ["text_encoder"] * 80 + ["close text_encoder"]

    if prediction == "times_out":
        with pytest.raises(TimeoutError):
            performance.main(arguments)
        assert events == [*encoding, "detector", "close detector"]
        assert not (tmp_path / "report").exists()
        return

    performance.main(arguments)

    # The check, the warm-up and the latency pass, then the throughput pass under telemetry. Encoding was checked above.
    timed = ["detector"] * 4 + ["telemetry"] + ["detector"] * 2
    timed_text = ["text_encoder"] * 3 + ["telemetry"] + ["text_encoder"] * 2
    assert events == [
        *encoding,
        *timed,
        "close detector",
        "benchmark detector",
        *timed_text,
        "close text_encoder",
        "benchmark text_encoder",
    ]
    # The 80 names, Core's inputs, then one tokenization for each timed prompt.
    assert tokenized[80:] == ["person"] * 6

    # Each prediction letterboxes the white 1280x720 frame to rows 140 to 499 of the detector's input.
    for image, _, mask in detector_inputs:
        np.testing.assert_allclose(image[[139, 140, 499, 500], 0, 0], [114 / 255, 1, 1, 114 / 255], rtol=1e-6)
        assert mask.sum() == 80

    report = json.loads((tmp_path / "report/model-report.json").read_text(encoding="utf-8"))
    assert (report["scope"], list(report["components"])) == ("components", ["text_encoder", "detector"])
    detector = report["components"]["detector"]
    # Each component's speed comes from its timed predictions. Core gives only the MLA stats.
    for component in report["components"].values():
        assert component["metrics"]["throughput_fps"] != core_report["fps"]
        assert component["mla_layer_stats"] == core_report["mla_layer_stats"]
        assert component["mla_stage_stats"] == core_report["mla_stage_stats"]
    assert detector["execution_plan"] == {"model": "detector"}
    assert "coco-2017-val 1.png in a 1280x720 RGB frame" in detector["workload"]
