from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def test_inference_cli_prints_the_top_class_of_the_image(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    class_logits: Callable,
    build_mpk: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    pyneat_runners(class_logits)
    # Larger than the class's default 1280x720 limit.
    image = np.random.default_rng(0).integers(0, 256, (900, 1600, 3), np.uint8)
    path = tmp_path / "frame.png"
    assert cv2.imwrite(str(path), image[..., ::-1])

    assert load_script("inference").main(["--model-package-dir", str(build_mpk.parent), "--input", str(path)]) == 0

    (logits,) = class_logits(image)
    top = int(np.argmax(logits))
    assert capsys.readouterr().out == f"class={top} logit={logits[0, top]:.3f}\n"


def test_queued_accuracy_scores_each_image_as_synchronous_infer(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    class_logits: Callable,
    imagenet_images: list[Path],
    label_imagenet: Callable,
    build_mpk: Path,
    tmp_path: Path,
) -> None:
    pytest.importorskip("cv2")
    pil_image = pytest.importorskip("PIL.Image")
    pyneat_runners(class_logits)
    accuracy, inference = load_script("accuracy"), load_script("inference")
    with inference.Vgg16(build_mpk.parent) as classifier:
        images = [np.asarray(pil_image.open(path).convert("RGB")) for path in imagenet_images]
        ranked = [np.argsort(-classifier.infer(image), kind="stable") for image in images]
    # Per image: the first, fifth or sixth-ranked class. The images fill the queue of four and leave a tail.
    dataset = label_imagenet(imagenet_images, [int(order[(0, 4, 5)[i % 3]]) for i, order in enumerate(ranked)])
    output = tmp_path / "out"

    args = ["--mpk", f"model={build_mpk}", "--dataset", f"imagenet-2012-val={dataset}", "--output", str(output)]
    assert accuracy.main(args) == 0

    scored = json.loads((output / "model-report.json").read_text(encoding="utf-8"))["datasets"]["imagenet-2012-val"]
    assert scored["metrics"] == {"top1_accuracy": 2 / 6, "top5_accuracy": 4 / 6}
    assert (scored["evaluated_samples"], scored["available_samples"]) == (6, 6)


def test_classifier_rejects_the_batch_norm_package(load_script: Callable[[str], ModuleType], tmp_path: Path) -> None:
    (tmp_path / "vgg_16_bn_w8a8_mpk.tar.gz").touch()

    with pytest.raises(ValueError, match="expected one vgg_16 model MPK"):
        load_script("inference").Vgg16(tmp_path)


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["imagenet-2012-val"]["evaluated_samples"] == 50000
