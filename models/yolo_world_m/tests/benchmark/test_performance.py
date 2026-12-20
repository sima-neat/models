from __future__ import annotations

import importlib.util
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


@pytest.fixture
def opencv(monkeypatch) -> None:
    """A stand-in only where OpenCV is missing, as on the DevKit, so the shared frame reader never caches a mock."""
    if importlib.util.find_spec("cv2") is None:
        monkeypatch.setitem(sys.modules, "cv2", MagicMock())


class _Tokenizer:
    """CLIP-like IDs: start, one ID per word, end-of-text, padded with end-of-text to 77."""

    def no_truncation(self) -> None:
        pass

    def enable_padding(self, **kwargs) -> None:
        pass

    def encode(self, name: str) -> SimpleNamespace:
        ids = [49406, *(1000 + len(word) for word in name.split()), 49407]
        return SimpleNamespace(ids=ids + [49407] * (77 - len(ids)))


def _archive(path: Path, inputs: list[str]) -> Path:
    manifest = json.dumps({"input_nodes": [{"name": name} for name in inputs]}).encode()
    path.parent.mkdir(parents=True)
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo("component/model_mpk.json")
        info.size = len(manifest)
        archive.addfile(info, io.BytesIO(manifest))
    return path


@pytest.mark.parametrize("precheck", ["passes", "times_out"])
def test_real_precheck_runs_infer_and_releases_its_runner_before_timing(
    tmp_path, load_script, monkeypatch, opencv, precheck
):
    """The precheck runs the inference class itself; a failed one stops the stage before any timing."""
    cv2 = pytest.importorskip("cv2")
    if isinstance(cv2, MagicMock):
        pytest.skip("needs OpenCV")
    monkeypatch.setitem(
        sys.modules, "tokenizers", SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda path: _Tokenizer()))
    )
    events = []
    pyneat = MagicMock()
    pyneat.BenchmarkOptions.side_effect = SimpleNamespace
    pyneat.Tensor.from_numpy.side_effect = lambda value, **kwargs: value
    shapes = {"token_embeddings": (1, 77, 512), "eos_selector": (1, 96, 1)}
    shapes |= {"images": (640, 640, 3), "text_embeddings": (80, 512), "prompt_mask": (80,)}

    def model(path, options):
        component = MagicMock(name=Path(path).name)
        names = ["token_embeddings", "eos_selector"] if "text_encoder" in path else list(shapes)[2:]
        component.input_specs.return_value = [SimpleNamespace(shape=shapes[name]) for name in names]
        runner = component.build.return_value
        runner.close.side_effect = lambda: events.append(("close", "text" if "text" in path else "detector"))
        if "text_encoder" in path:
            runner.run.side_effect = lambda tensors, timeout_ms: [SimpleNamespace(to_numpy=lambda copy: np.eye(512)[0])]
        elif precheck == "passes":
            runner.run.side_effect = lambda tensors, timeout_ms: events.append(("infer", tensors)) or tensors
        else:
            runner.run.side_effect = TimeoutError("detector timed out")
        component.benchmark.side_effect = lambda options: events.append(("benchmark", options.inputs))
        return component

    pyneat.Model.side_effect = model
    pyneat.decode_bbox.side_effect = lambda outputs, strict: [
        SimpleNamespace(to_numpy=lambda copy: np.array([[1, 2, 3, 4, 0.5, 0]], np.float32))
    ]
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    performance = load_script("performance")
    monkeypatch.setattr(performance.model_report, "from_performance", lambda result, models, workload: workload)
    monkeypatch.setattr(performance.model_report, "from_component_performance", lambda value: MagicMock())

    dataset = tmp_path / "coco"
    (dataset / "annotations").mkdir(parents=True)
    categories = [{"id": index, "name": f"class {index}"} for index in range(1, 81)]
    images = [{"id": 1, "file_name": "1.png"}]
    (dataset / "annotations/instances_val2017.json").write_text(
        json.dumps({"categories": categories, "images": images})
    )
    (dataset / "val2017").mkdir()
    rng = np.random.default_rng(0)
    assert cv2.imwrite(str(dataset / "val2017/1.png"), rng.integers(0, 256, (333, 500, 3), np.uint8))
    compiled = tmp_path / "compiled"
    mpks = {
        role: _archive(compiled / role / f"yolo_world_m_w16a16_w8a8_mixed_{role}_mpk.tar.gz", names)
        for role, names in (("text_encoder", list(shapes)[:2]), ("detector", list(shapes)[2:]))
    }
    assets = compiled / "prompt_assets"
    assets.mkdir()
    (assets / "tokenizer.json").write_text("{}")
    np.lib.format.open_memmap(assets / "token_embedding_table.npy", mode="w+", dtype=np.float32, shape=(49408, 512))
    args = ["--mpk", f"text_encoder={mpks['text_encoder']}", "--mpk", f"detector={mpks['detector']}"]
    args += ["--dataset", f"coco-2017-val={dataset}", "--output", str(tmp_path / "report")]

    if precheck == "times_out":
        with pytest.raises(TimeoutError):
            performance.main(args)
        assert ("close", "detector") in events
        assert not any(event[0] == "benchmark" for event in events)
        return

    performance.main(args)

    kinds = [event[0] if event[0] != "close" else event for event in events]
    assert kinds == [("close", "text"), "infer", ("close", "detector"), "benchmark", "benchmark"]
    (_, checked), (_, timed) = events[1], events[4]
    for checked_tensor, timed_tensor in zip(checked, timed, strict=True):
        np.testing.assert_array_equal(checked_tensor, timed_tensor, strict=True)
