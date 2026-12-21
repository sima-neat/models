from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    # model.yaml declares no sample, so the run scores all 2346 val2017 images with a labelled person.
    coco = accuracy["datasets"]["coco-2017-val"]
    assert coco["available_samples"] == coco["evaluated_samples"] == 2346


# YOLO26n-pose's tests cover the image selection, queued scoring and baseline decoder that this model shares with it.


def test_cli_prints_confident_people_in_image_pixels(
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    package = tmp_path / "yolo26s_pose_w16a16"
    package.mkdir()
    (package / "yolo26s_pose_w16a16_mpk.tar.gz").touch()
    image = tmp_path / "people.png"
    assert cv2.imwrite(str(image), np.zeros((800, 1400, 3), np.uint8))

    # Only the first person is confident enough to print.
    boxes = np.array([[2, 4, 1398, 796, 0.75, 0], [2, 4, 1398, 796, 0.125, 0]], np.float32)
    keypoints = np.array([[[index, 799, 0.5] for index in range(17)]] * 2, np.float32)
    pyneat_runners(lambda frame: [boxes, keypoints])
    sys.modules["pyneat"].decode_pose.side_effect = lambda outputs, clamp_to, strict: [
        SimpleNamespace(boxes=outputs[0], keypoints=outputs[1])
    ]

    assert load_script("inference").main(["--model-package-dir", str(package), "--input", str(image)]) == 0

    points = " ".join(f"{index}.0,799.0,0.50" for index in range(17))
    assert capsys.readouterr().out == f"score=0.750 box=[2.0, 4.0, 1398.0, 796.0] keypoints={points}\n"
