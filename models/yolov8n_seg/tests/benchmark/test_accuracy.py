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


# YOLO26n-seg's tests cover the shared mask geometry and queued scoring.


def test_cli_prints_confident_detections_with_masks_in_image_pixels(
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    package = tmp_path / "yolov8n_seg_w16a16"
    package.mkdir()
    (package / "yolov8n_seg_w16a16_mpk.tar.gz").touch()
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


def test_baseline_applies_dfl_and_class_wise_nms_as_the_native_decoder_does(load_script) -> None:
    from model_report import boxdecode, yolo_instance_baseline

    heads = [np.zeros((1, channels, size, size), np.float32) for channels in (64, 80, 32) for size in (80, 40, 20)]
    prototypes = np.zeros((1, 32, 160, 160), np.float32)
    prototypes[0, 5] = 1.0
    for logits in heads[3:6]:
        logits[:] = -20.0
    # Uniform bins put every edge 7.5 cells from its cell center. The stride-8 cells in row 30 overlap by more than 0.7.
    # Column 31 repeats class 7 at a lower score, and column 32 is another class.
    for column, label, logit, coefficient in [(30, 7, 3.0, 1.0), (31, 7, 2.0, 2.0), (32, 9, 1.0, -1.0)]:
        heads[3][0, label, 30, column] = logit
        heads[6][0, 5, 30, column] = coefficient
    selection = boxdecode.Selection(300, 0.001, 0.7)

    boxes, masks = yolo_instance_baseline.decode_dfl_segmentation(
        [*heads, prototypes], (8, 16, 32), selection, 640, 480
    )

    scores = 1 / (1 + np.exp([-3.0, -1.0]))
    np.testing.assert_allclose(
        boxes, [[184, 104, 304, 224, scores[0], 7], [200, 104, 320, 224, scores[1], 9]], rtol=1e-6
    )
    # Each mask uses its own cell's coefficients and covers its box at a quarter of the input resolution.
    expected = np.zeros((2, 160, 160), np.uint8)
    expected[0, 46:76, 46:76] = int(255 / (1 + np.exp(-1)))
    expected[1, 46:76, 50:80] = int(255 / (1 + np.exp(1)))
    np.testing.assert_array_equal(masks, expected, strict=True)
