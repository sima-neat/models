from __future__ import annotations

import importlib.util
import random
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
    assert list(performance["components"]) == ["image_encoder", "text_encoder"]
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


@pytest.fixture
def opencv(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stand-in only where OpenCV is missing, so the shared frame reader never caches a mock."""
    if importlib.util.find_spec("cv2") is None:
        monkeypatch.setitem(sys.modules, "cv2", MagicMock())


def test_performance_predicts_once_then_times_each_encoder(tmp_path, load_script, monkeypatch, opencv, capsys):
    pyneat = MagicMock()
    pyneat.BenchmarkOptions.side_effect = SimpleNamespace
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    script = load_script("performance")
    images = tmp_path / "imagenet/val2012"
    images.mkdir(parents=True)
    for name in ("ILSVRC2012_val_00000003.JPEG", "ILSVRC2012_val_00000001.JPEG", "ILSVRC2012_val_00000002.JPEG"):
        (images / name).touch()
    # Compile output: each MPK in its component folder, the text assets beside the text encoder MPK, and
    # license-only resources.
    compiled = tmp_path / "compiled"
    mpks = {}
    for role in ("image_encoder", "text_encoder"):
        mpks[role] = compiled / role / f"siglip2_vit_b_16_w16a16_{role}_mpk.tar.gz"
        mpks[role].parent.mkdir(parents=True)
        mpks[role].write_bytes(role.encode())
    (compiled / "text_encoder/tokenizer.json").touch()
    resources = tmp_path / "resources"
    (resources / "licenses").mkdir(parents=True)
    events, staged_dirs = [], []

    class Model:
        CONTEXT_TOKENS = 64
        prepare_image = staticmethod(lambda image: events.append("transform"))

        def __init__(self, model_package_dir):
            package_path = Path(model_package_dir)
            staged_dirs.append(package_path)
            linked = {path.name: path.resolve() for path in package_path.iterdir()}
            assert linked == {
                "siglip2_vit_b_16_staged_image_encoder_mpk.tar.gz": mpks["image_encoder"].resolve(),
                "siglip2_vit_b_16_staged_text_encoder_mpk.tar.gz": mpks["text_encoder"].resolve(),
                "text_encoder": (compiled / "text_encoder").resolve(),
            }
            self.image_encoder, self.text_encoder = MagicMock(name="image_encoder"), MagicMock(name="text_encoder")
            for fps, component in ((130.0, self.image_encoder), (460.0, self.text_encoder)):
                # Core reads the archive while it measures, so the staged package must still exist.
                component.benchmark.side_effect = lambda options, component=component, fps=fps: (
                    events.append(("benchmark", component._mock_name, options, package_path.is_dir()))
                    or SimpleNamespace(fps=fps, latency_ms=1000 / fps)
                )

        def __enter__(self):
            return self

        def __exit__(self, *_):
            events.append("close")

        def encode_text(self, prompts):
            events.append(("encode", tuple(prompts)))
            return "text embeddings"

        def infer(self, image, text_embeddings):
            events.append(("infer", int(image[0, 0, 0]), text_embeddings))

        def image_inputs(self, image):
            return [f"image:{int(image[0, 0, 0])}"]

        def text_inputs(self, prompt):
            return [f"text:{prompt}"]

    monkeypatch.setattr(script, "Siglip2VitB16", Model)
    monkeypatch.setattr(script, "read_rgb", lambda path: np.full((375, 500, 3), int(path.stem[-1]), np.uint8))
    reports = {}
    saved_report = MagicMock()
    monkeypatch.setattr(
        script.model_report, "from_performance", lambda result, models, workload: SimpleNamespace(w=workload)
    )
    monkeypatch.setattr(
        script.model_report, "from_component_performance", lambda value: reports.update(value) or saved_report
    )

    output = tmp_path / "report"
    script.main(
        [
            f"--mpk=image_encoder={mpks['image_encoder']}",
            f"--mpk=text_encoder={mpks['text_encoder']}",
            f"--dataset=imagenet-2012-val={tmp_path / 'imagenet'}",
            f"--output={output}",
            f"--resources={resources}",
        ]
    )

    seeded = random.Random(0).choice(sorted(images.glob("*.JPEG")))
    # One prediction on the measured image with the prompt prepared once, and closed runners before timing.
    assert events[:3] == [
        ("encode", ("itap of a goldfish.",)),
        ("infer", int(seeded.stem[-1]), "text embeddings"),
        "close",
    ]
    (_, image_name, image_options, image_live), (_, text_name, text_options, text_live) = events[3:5]
    assert image_live and text_live and not staged_dirs[0].exists()
    assert (image_name, text_name) == ("image_encoder", "text_encoder")
    assert image_options.inputs == [f"image:{int(seeded.stem[-1])}"]
    assert text_options.inputs == ["text:itap of a goldfish."]
    # The CPU transform is timed on its own, after the encoders.
    assert events[5:] == ["transform"] * script.TRANSFORM_RUNS
    assert set(reports) == {"image_encoder", "text_encoder"}
    assert reports["image_encoder"].w.startswith(f"imagenet-2012-val {seeded.name}, 500x375 RGB prepared on the CPU")
    for report in reports.values():
        assert report.w.count("Not timed:") == 1
        assert report.w.rstrip(".").split("Not timed:")[1]
    saved_report.save.assert_called_once_with(output)
    printed = capsys.readouterr().out
    assert "image_encoder: 130.0 inferences/s" in printed and "CPU transform:" in printed
