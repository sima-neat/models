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
    assert accuracy["datasets"]["coco-2017-val"]["evaluated_samples"] == 5000


# YOLO26n-seg's tests cover the mask geometry and queued scoring that this model shares with it, and YOLOv8n-seg's
# cover the baseline decoder.


def test_cli_prints_confident_detections_with_masks_in_image_pixels(
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    package = tmp_path / "yolov8x_seg_w16a16"
    package.mkdir()
    (package / "yolov8x_seg_w16a16_mpk.tar.gz").touch()
    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), np.zeros((800, 1400, 3), np.uint8))

    # Both masks fill the left half of the letterboxed input. Only the first detection is confident enough to print.
    boxes = np.array([[2, 4, 1398, 796, 0.75, 79], [2, 4, 1398, 796, 0.125, 0]], np.float32)
    masks = np.zeros((2, 160, 160), np.uint8)
    masks[:, :, :80] = 255
    pyneat_runners(lambda frame: [boxes, masks])
    sys.modules["pyneat"].decode_segmentation.side_effect = lambda outputs, clamp_to, strict: [
        SimpleNamespace(boxes=outputs[0], masks=outputs[1])
    ]

    assert load_script("inference").main(["--model-package-dir", str(package), "--input", str(image)]) == 0

    # The mask covers image columns 2 to 700 and rows 4 to 796.
    assert capsys.readouterr().out == "class=79 score=0.750 box=[2.0, 4.0, 1398.0, 796.0] mask_pixels=552816\n"
