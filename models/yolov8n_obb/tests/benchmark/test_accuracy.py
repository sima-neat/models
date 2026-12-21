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


def test_predict_stops_on_a_lost_result(
    pyneat_runners: Callable, load_script: Callable[[str], ModuleType], build_mpk: Path, tmp_path: Path
) -> None:
    cv2 = pytest.importorskip("cv2")
    # The second window's pull returns no tensors, as one that timed out does.
    pyneat_runners(lambda tile: [] if tile[0, 0, 0] == 255 else [np.zeros((0, 7))])
    accuracy, inference = load_script("accuracy"), load_script("inference")
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[0, 256] = 255
    assert cv2.imwrite(str(tmp_path / "P0001.png"), frame)
    accuracy.pyneat.decode_obb = lambda outputs: [_decoded(outputs[0].to_numpy(copy=False))]

    with (
        inference.Yolov8nObb(build_mpk.parent) as model,
        pytest.raises(RuntimeError, match=r"P0001.png.*origin=\(256, 0\)"),
    ):
        accuracy.predict(model, tmp_path, ["P0001.png"])


def test_infer_runs_one_720p_frame_whole(
    monkeypatch: pytest.MonkeyPatch,
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    build_mpk: Path,
) -> None:
    runners = pyneat_runners(lambda frame: [np.array([[640.0, 360, 64, 32, 0.25, 0.9, 2]])])
    inference = load_script("inference")
    inference.pyneat.Model.return_value.preprocess_requirements.return_value.output_dtype = "INT8"

    monkeypatch.setattr(inference.pyneat, "decode_obb", lambda outputs: [_decoded(outputs[0].to_numpy(copy=False))])
    frame = np.zeros((720, 1280, 3), np.uint8)

    with inference.Yolov8nObb(build_mpk.parent) as model:
        assert model.uses_cpu_letterbox is False
        found = model.infer(frame)
        with pytest.raises(ValueError, match="exceeds the configured 1280x720"):
            model.infer(np.zeros((721, 1280, 3), np.uint8))

    preprocess = inference.pyneat.ModelOptions.return_value.preprocess
    assert (preprocess.input_max_width, preprocess.input_max_height) == (1280, 720)
    ((image,),) = runners[0].inputs
    np.testing.assert_array_equal(image, frame)
    np.testing.assert_array_equal(found.boxes, [[640, 360, 64, 32, 0.25]])


def test_bf16_infer_letterboxes_720p_and_unletterboxes_detections(
    monkeypatch: pytest.MonkeyPatch,
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    build_mpk: Path,
) -> None:
    pytest.importorskip("cv2")
    # 720p box (400, 200, 80, 40, 0.25) maps to 1024x1024 canvas box (320, 384, 64, 32, 0.25) with gain=0.8, top=224.
    runners = pyneat_runners(lambda canvas: [np.array([[320.0, 384.0, 64.0, 32.0, 0.25, 0.9, 2]])])
    inference = load_script("inference")
    inference.pyneat.Model.return_value.preprocess_requirements.return_value.output_dtype = "EVXX_BFLOAT16"
    monkeypatch.setattr(inference.pyneat, "decode_obb", lambda outputs: [_decoded(outputs[0].to_numpy(copy=False))])
    frame = np.zeros((720, 1280, 3), np.uint8)

    with inference.Yolov8nObb(build_mpk.parent) as model:
        assert model.uses_cpu_letterbox is True
        found = model.infer(frame)
        with pytest.raises(ValueError, match="exceeds the configured 1280x720"):
            model.infer(np.zeros((721, 1280, 3), np.uint8))

    preprocess = inference.pyneat.ModelOptions.return_value.preprocess
    assert (preprocess.input_max_width, preprocess.input_max_height) == (1024, 1024)
    ((canvas,),) = runners[0].inputs
    assert canvas.shape == (1024, 1024, 3)
    assert (canvas[:224] == 114).all() and (canvas[800:] == 114).all() and (canvas[224:800] == 0).all()
    np.testing.assert_allclose(found.boxes, [[400.0, 200.0, 80.0, 40.0, 0.25]], atol=1e-5)


def test_bf16_predictions_unletterbox_non_1024_dota_tiles(
    monkeypatch: pytest.MonkeyPatch,
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    build_mpk: Path,
    tmp_path: Path,
) -> None:
    cv2 = pytest.importorskip("cv2")
    layouts = {
        "P0001.png": ((720, 1280), (600, 304, 64, 32)),
        "P0002.png": ((700, 900), (396, 200, 72, 36)),
        "P0003.png": ((1024, 823), (100, 512, 64, 32)),
        "P0004.png": ((40, 61), (20, 8, 16, 8)),
        "P0005.png": ((1100, 900), (300, 1040, 64, 32)),
        "P0006.png": ((720, 1280), None),
    }
    for name, ((height, width), box) in layouts.items():
        image = np.zeros((height, width, 3), np.uint8)
        if box is not None:
            x, y, w, h = box
            image[y : y + h, x : x + w] = 255
        assert cv2.imwrite(str(tmp_path / name), image)

    def detect_on_canvas(canvas: np.ndarray) -> list[np.ndarray]:
        ys, xs = np.nonzero(canvas[:, :, 0] > 127)
        if not len(xs):
            return [np.zeros((0, 7))]
        left, top, right, bottom = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        score = 0.5 + 0.4 * left / canvas.shape[1]
        return [np.array([[(left + right) / 2, (top + bottom) / 2, right - left, bottom - top, 0.25, score, 2]])]

    runners = pyneat_runners(detect_on_canvas)
    inference, accuracy = load_script("inference"), load_script("accuracy")
    inference.pyneat.Model.return_value.preprocess_requirements.return_value.output_dtype = "EVXX_BFLOAT16"
    monkeypatch.setattr(inference.pyneat, "decode_obb", lambda outputs: [_decoded(outputs[0].to_numpy(copy=False))])

    with inference.Yolov8nObb(build_mpk.parent, max_frame_width=1024, max_frame_height=1024) as model:
        assert model.uses_cpu_letterbox is True
        found, tiles, _ = accuracy.predict(model, tmp_path, list(layouts))
        # Exact subpixel un-letterboxing on an upscaled 900x900 tile (P0002) and 61x61 tile (P0004).
        for size in (900, 61):
            gain = 1024 / size
            row = np.array([[20.0 * gain, 15.0 * gain, 12.0 * gain, 8.0 * gain, 0.25, 0.9, 2]])
            exact = model.detections(
                [SimpleNamespace(to_numpy=lambda *, copy, values=row: values)],
                width=size,
                height=size,
            )
            np.testing.assert_allclose(exact.boxes, [[20.0, 15.0, 12.0, 8.0, 0.25]], atol=1e-5)

    queued = [canvas for (canvas,) in runners[0].inputs]
    assert tiles == len(queued) == 2 + 1 + 1 + 1 + 2 + 2
    assert all(canvas.shape == (1024, 1024, 3) for canvas in queued)
    empty = found.pop("P0006.png")
    assert (empty.boxes.shape, empty.corners.shape, empty.scores.shape) == ((0, 5), (0, 4, 2), (0,))
    for name in found:
        x, y, w, h = layouts[name][1]
        atol = 1.0 if name in {"P0002.png", "P0004.png"} else 1e-5
        np.testing.assert_allclose(found[name].boxes, [[x + w / 2, y + h / 2, w, h, 0.25]], atol=atol)
        assert found[name].class_ids.tolist() == [2] and found[name].class_ids.dtype == np.int64


def test_cli_pads_a_frame_whose_letterbox_would_scale_its_sides_differently(
    monkeypatch: pytest.MonkeyPatch,
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    build_mpk: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    # 768 * 1024 / 1366 is not a whole number, and Neat decodes rotated boxes only with one scale for both sides.
    image = np.random.default_rng(0).integers(0, 256, (768, 1366, 3), np.uint8)
    path = tmp_path / "aerial.png"
    assert cv2.imwrite(str(path), image[:, :, ::-1])
    runners = pyneat_runners(lambda frame: [np.array([[640.0, 360, 64, 32, 0.0, 0.9, 2]])])
    inference = load_script("inference")
    inference.pyneat.Model.return_value.preprocess_requirements.return_value.output_dtype = "INT8"
    monkeypatch.setattr(inference.pyneat, "decode_obb", lambda outputs: [_decoded(outputs[0].to_numpy(copy=False))])

    assert inference.main(["--model-package-dir", str(build_mpk.parent), "--input", str(path)]) == 0

    ((frame,),) = runners[0].inputs
    assert frame.shape == (1366, 1366, 3)
    np.testing.assert_array_equal(frame[:768], image)
    assert (frame[768:] == 114).all()
    preprocess = inference.pyneat.ModelOptions.return_value.preprocess
    assert (preprocess.input_max_width, preprocess.input_max_height) == (1366, 1366)
    assert "box=[640.0, 360.0, 64.0, 32.0, 0.000]" in capsys.readouterr().out
