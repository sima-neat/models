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


def _decoded(rows: np.ndarray) -> SimpleNamespace:
    """Core's oriented-box result for rows [x, y, w, h, angle, score, class]."""
    fields = {"geometry": rows[:, :5], "scores": rows[:, 5], "class_ids": rows[:, 6].astype(np.int32)}
    return SimpleNamespace(
        **{name: SimpleNamespace(to_numpy=lambda *, copy, v=values: v) for name, values in fields.items()}
    )


def test_cli_runs_a_720p_frame_whole(
    monkeypatch: pytest.MonkeyPatch,
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    build_mpk: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    # One bright storage tank.
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[304:336, 600:664] = 255
    image = tmp_path / "aerial.png"
    assert cv2.imwrite(str(image), frame)

    def detect(image: np.ndarray) -> list[np.ndarray]:
        """Return the bright object as the row [x, y, w, h, angle, score, class] in image pixels."""
        ys, xs = np.nonzero(image[:, :, 0])
        left, top, right, bottom = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        return [np.array([[(left + right) / 2, (top + bottom) / 2, right - left, bottom - top, 0, 0.9, 2]])]

    runners = pyneat_runners(detect)
    inference = load_script("inference")
    inference.pyneat.Model.return_value.preprocess_requirements.return_value.output_dtype = "INT8"
    monkeypatch.setattr(inference.pyneat, "decode_obb", lambda outputs: [_decoded(outputs[0].to_numpy(copy=False))])

    assert inference.main(["--model-package-dir", str(build_mpk.parent), "--input", str(image)]) == 0

    ((image_rgb,),) = runners[0].inputs
    np.testing.assert_array_equal(image_rgb, frame)
    (line,) = capsys.readouterr().out.splitlines()
    assert line == (
        "class=storage-tank score=0.900 box=[632.0, 320.0, 64.0, 32.0, 0.000] "
        "corners=664.0,336.0 664.0,304.0 600.0,304.0 600.0,336.0"
    )
