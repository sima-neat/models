from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

# ImageNet-like geometry: landscape, portrait, wide, smaller than the crop, and a 119-pixel crop margin on each
# axis, where rounding half to even starts the crop at 60 rather than 59.
SHAPES = [(375, 500), (500, 333), (120, 1000), (48, 32), (343, 256), (256, 343)]


def _logits(image: np.ndarray) -> list[np.ndarray]:
    """Logits seeded by every input byte, so a wrong or reordered input changes the prediction."""
    seed = int.from_bytes(hashlib.sha256(image.tobytes()).digest()[:8], "little")
    return [np.random.default_rng(seed).standard_normal((1, 1000)).astype(np.float32)]


def _write_images(directory: Path, pil_image: ModuleType) -> list[Path]:
    """One JPEG per shape, named in shape order."""
    directory.mkdir(parents=True)
    paths = []
    for index, (height, width) in enumerate(SHAPES):
        rows, columns = np.mgrid[0:height, 0:width]
        pixels = np.stack([rows * 255 // height, columns * 255 // width, (rows * 7 + columns * 13 + index) % 256], -1)
        paths.append(directory / f"{index:02d}.JPEG")
        pil_image.fromarray(pixels.astype(np.uint8)).save(paths[-1], quality=90)
    return paths


def _package(tmp_path: Path) -> Path:
    package = tmp_path / "resnet_18_w8a8"
    package.mkdir()
    (package / "resnet_18_w8a8_mpk.tar.gz").touch()
    return package


def test_inference_cli_prints_the_top_class_of_the_prepared_image(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pil_image = pytest.importorskip("PIL.Image")
    runners = pyneat_runners(_logits)
    inference, calibration = load_script("inference"), load_script("calibration")
    image = _write_images(tmp_path / "images", pil_image)[-1]
    expected = calibration.preprocess_image(image.read_bytes())
    (logits,) = _logits(expected)

    assert inference.main(["--model-package-dir", str(_package(tmp_path)), "--input", str(image)]) == 0

    np.testing.assert_array_equal(runners[0].inputs, [[expected]])
    top = int(np.argmax(logits))
    assert capsys.readouterr().out == f"class={top} logit={logits[0, top]:.3f}\n"


def test_queued_accuracy_scores_each_image_as_synchronous_infer(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, tmp_path: Path
) -> None:
    pil_image = pytest.importorskip("PIL.Image")
    runners = pyneat_runners(_logits)
    accuracy, calibration, inference = load_script("accuracy"), load_script("calibration"), load_script("inference")
    dataset = tmp_path / "imagenet"
    paths = _write_images(dataset / "val2012", pil_image)
    with inference.Resnet18(_package(tmp_path)) as classifier:
        ranked = []
        for path in paths:
            with pil_image.open(path) as source:
                ranked.append(np.argsort(-classifier.infer(np.asarray(source.convert("RGB"))), kind="stable"))
    # Per image: the first, fifth or sixth-ranked class. The images fill the queue of four and leave a tail.
    labels = [int(order[(0, 4, 5)[index % 3]]) for index, order in enumerate(ranked)]
    document = {
        "categories": [{"id": index} for index in range(1000)],
        "images": [{"id": index, "file_name": path.name} for index, path in enumerate(paths)],
        "annotations": [{"image_id": index, "category_id": label} for index, label in enumerate(labels)],
    }
    (dataset / "annotations").mkdir()
    (dataset / "annotations" / "labels_val2012.json").write_text(json.dumps(document), encoding="utf-8")
    mpk = tmp_path / "resnet_18_w8a8_mpk.tar.gz"
    mpk.touch()
    args = ["--mpk", f"model={mpk}", "--dataset", f"imagenet-2012-val={dataset}", "--output", str(tmp_path / "out")]

    assert accuracy.main(args) == 0

    prepared = [[calibration.preprocess_image(path.read_bytes())] for path in paths]
    np.testing.assert_array_equal(runners[-1].inputs, prepared)
    report = json.loads((tmp_path / "out" / "model-report.json").read_text(encoding="utf-8"))
    scored = report["datasets"]["imagenet-2012-val"]
    assert scored["metrics"] == {"top1_accuracy": 2 / 6, "top5_accuracy": 4 / 6}
    assert (scored["evaluated_samples"], scored["available_samples"]) == (6, 6)


def test_classifier_rejects_another_models_package(load_script: Callable[[str], ModuleType], tmp_path: Path) -> None:
    (tmp_path / "resnet_50_w8a8_mpk.tar.gz").touch()

    with pytest.raises(ValueError, match="resnet_18"):
        load_script("inference").Resnet18(tmp_path)


def test_lost_result_stops_accuracy_without_a_report(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, tmp_path: Path
) -> None:
    pil_image = pytest.importorskip("PIL.Image")
    pyneat_runners(lambda image: [])
    accuracy = load_script("accuracy")
    (path,) = _write_images(tmp_path / "imagenet" / "val2012", pil_image)[:1]
    document = {
        "categories": [{"id": index} for index in range(1000)],
        "images": [{"id": 0, "file_name": path.name}],
        "annotations": [{"image_id": 0, "category_id": 0}],
    }
    (tmp_path / "imagenet" / "annotations").mkdir()
    (tmp_path / "imagenet" / "annotations" / "labels_val2012.json").write_text(json.dumps(document), encoding="utf-8")
    mpk = tmp_path / "resnet_18_w8a8_mpk.tar.gz"
    mpk.touch()
    args = ["--mpk", f"model={mpk}", "--dataset", f"imagenet-2012-val={tmp_path / 'imagenet'}"]

    with pytest.raises(RuntimeError, match="no result"):
        accuracy.main([*args, "--output", str(tmp_path / "out")])

    assert not (tmp_path / "out").exists()


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["imagenet-2012-val"]["evaluated_samples"] == 50000
