from __future__ import annotations

import importlib.util
import json
import random
import sys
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


def test_performance_predicts_once_then_times_each_component(tmp_path, load_script, monkeypatch, opencv):
    pyneat = MagicMock()
    pyneat.BenchmarkOptions.side_effect = SimpleNamespace
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    performance = load_script("performance")
    dataset = tmp_path / "coco"
    (dataset / "annotations").mkdir(parents=True)
    categories = [{"id": index, "name": f"class {index}"} for index in range(80, 0, -1)]
    images = [{"id": index, "file_name": f"{index:012}.jpg"} for index in (3, 1, 2)]
    (dataset / "annotations/instances_val2017.json").write_text(
        json.dumps({"categories": categories, "images": images})
    )
    # Compile output: each component in its own folder, prompt_assets beside them, and license-only resources.
    compiled = tmp_path / "compiled"
    mpks = {}
    for role in ("text_encoder", "detector"):
        mpks[role] = compiled / role / f"yolo_world_s_w16a16_w8a8_mixed_{role}_mpk.tar.gz"
        mpks[role].parent.mkdir(parents=True)
        mpks[role].write_bytes(role.encode())
    (compiled / "prompt_assets").mkdir()
    (compiled / "prompt_assets" / "tokenizer.json").touch()
    resources = tmp_path / "resources"
    (resources / "licenses").mkdir(parents=True)
    events = []
    staged_dirs = []

    class Model:
        PROMPT_SLOTS, IMAGE_SIZE, CONTEXT_TOKENS = 80, 640, 77
        top_k, score_threshold, iou_threshold = 300, 0.001, 0.7
        prepare_image = staticmethod(lambda image: (image + 1, None))

        def __init__(self, model_package_dir):
            package_path = Path(model_package_dir)
            staged_dirs.append(package_path)
            linked = {path.name: path.resolve() for path in package_path.iterdir()}
            assert linked == {
                "yolo_world_s_staged_text_encoder_mpk.tar.gz": mpks["text_encoder"].resolve(),
                "yolo_world_s_staged_detector_mpk.tar.gz": mpks["detector"].resolve(),
                "prompt_assets": (compiled / "prompt_assets").resolve(),
            }
            self.text_encoder, self.detector = MagicMock(name="text_encoder"), MagicMock(name="detector")
            for component in (self.text_encoder, self.detector):
                # Core reads the archive while it measures, so the staged package must still exist.
                component.benchmark.side_effect = lambda options, component=component: events.append(
                    ("benchmark", component._mock_name, options, package_path.is_dir())
                )

        def __enter__(self):
            return self

        def __exit__(self, *_):
            events.append("close")

        def encode_prompts(self, names):
            events.append(("encode", tuple(names)))
            return "prepared"

        def infer(self, image, prompt_embeddings):
            events.append(("infer", int(image[0, 0, 0]), prompt_embeddings))

        def text_inputs(self, name):
            return [f"text:{name}"]

        def detector_inputs(self, image, prompt_embeddings):
            return [image, prompt_embeddings]

    monkeypatch.setattr(performance, "YoloWorldS", Model)
    monkeypatch.setattr(performance, "read_rgb", lambda path: np.full((2, 2, 3), int(path.stem), np.uint8))
    reports = {}
    saved_report = MagicMock()
    monkeypatch.setattr(
        performance.model_report, "from_performance", lambda result, models, workload: SimpleNamespace(w=workload)
    )
    monkeypatch.setattr(
        performance.model_report, "from_component_performance", lambda value: reports.update(value) or saved_report
    )

    output = tmp_path / "report"
    performance.main(
        [
            "--mpk",
            f"text_encoder={mpks['text_encoder']}",
            "--mpk",
            f"detector={mpks['detector']}",
            "--dataset",
            f"coco-2017-val={dataset}",
            "--output",
            str(output),
            "--resources",
            str(resources),
        ]
    )

    seeded = random.Random(0).choice(sorted(images, key=lambda image: image["id"]))
    # One prediction on the measured image, with the names prepared once, and closed runners before timing.
    assert events[:3] == [
        ("encode", tuple(f"class {index}" for index in range(1, 81))),
        ("infer", seeded["id"], "prepared"),
        "close",
    ]
    (_, text_name, text_options, text_live), (_, detector_name, detector_options, detector_live) = events[3:]
    assert text_live and detector_live
    assert not staged_dirs[0].exists()
    assert (text_name, detector_name) == ("text_encoder", "detector")
    assert text_options.inputs == ["text:person"]
    assert detector_options.inputs[1] == "prepared"
    assert set(reports) == {"text_encoder", "detector"}
    assert "top 300 above 0.001, NMS 0.7" in reports["detector"].w
    assert reports["detector"].w.startswith(f"coco-2017-val {seeded['file_name']}, prepared 640x640")
    for report in reports.values():
        assert report.w.count("Not timed:") == 1
        assert report.w.rstrip(".").split("Not timed:")[1]
    saved_report.save.assert_called_once_with(output)
