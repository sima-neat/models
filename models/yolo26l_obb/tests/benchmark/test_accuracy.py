from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

DOTA_VAL = "dota-v1-0-val"
# The images in DOTA-v1.0 val.
DOTA_VAL_IMAGES = 458


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_accuracy_scores_every_dota_val_image_and_class_within_the_detection_cap(accuracy: dict[str, Any]) -> None:
    dota = accuracy["datasets"][DOTA_VAL]
    details = dota["details"]

    # A sampled run, or a dataset missing images, reports fewer than the whole split.
    assert dota["evaluated_samples"] == dota["available_samples"] == DOTA_VAL_IMAGES
    # DOTA-v1.0 val labels all 15 classes.
    assert len(details["class_ap50"]) == 15
    # Every image has at least one window, and each window keeps at most 300 detections before the merge.
    assert details["tiles"] >= dota["evaluated_samples"]
    assert 0 < details["detections"] <= 300 * details["tiles"]


def test_cli_merges_the_two_windows_of_a_720p_frame(
    monkeypatch: pytest.MonkeyPatch,
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    build_mpk: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    # One bright storage tank where the windows at x = 0 and x = 256 overlap.
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[304:336, 600:664] = 255
    image = tmp_path / "aerial.png"
    assert cv2.imwrite(str(image), frame)

    def detect(tile: np.ndarray) -> list[np.ndarray]:
        """Return the bright object as the row [x, y, w, h, angle, score, class] in tile pixels."""
        ys, xs = np.nonzero(tile[:, :, 0])
        left, top, right, bottom = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        return [np.array([[(left + right) / 2, (top + bottom) / 2, right - left, bottom - top, 0, 0.9, 2]])]

    def decode_obb(outputs: list[Any]) -> list[SimpleNamespace]:
        rows = outputs[0].to_numpy(copy=False)
        fields = {"geometry": rows[:, :5], "scores": rows[:, 5], "class_ids": rows[:, 6].astype(np.int32)}
        return [
            SimpleNamespace(
                **{name: SimpleNamespace(to_numpy=lambda *, copy, v=values: v) for name, values in fields.items()}
            )
        ]

    runners = pyneat_runners(detect)
    inference = load_script("inference")
    monkeypatch.setattr(inference.pyneat, "decode_obb", decode_obb)

    assert inference.main(["--model-package-dir", str(build_mpk.parent), "--input", str(image)]) == 0

    # Both windows find the tank, and the merge keeps it once, in image pixels.
    assert len(runners[0].inputs) == 2
    (line,) = capsys.readouterr().out.splitlines()
    assert line == (
        "class=storage-tank score=0.900 box=[632.0, 320.0, 64.0, 32.0, 0.000] "
        "corners=664.0,336.0 664.0,304.0 600.0,304.0 600.0,336.0"
    )
