from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

VIEW = (540, 960)


def test_d1_all_counts_errors_over_both_3_px_and_5_percent(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    truth = np.array([[100.0, 100.0, 40.0, 40.0, 191.0, 0.0, -3.0, 192.0]], np.float32)
    disparity = truth + np.array([[-4.8, 6.0, 3.0, 3.5, 20.0, 9.0, 9.0, 20.0]], np.float32)

    # Of the five pixels between 0 and 192, 6 px off 100, 3.5 px off 40 and 20 px off 191 exceed both bounds; 4.8 px
    # under 100 is not over 5% of 100, and 3 px off 40 is not over 3 px. The 0, -3 and 192 px pixels are not counted,
    # though 20 px off 192 would exceed both bounds too.
    assert accuracy.d1_all(disparity, truth) == pytest.approx(60.0)
    # A pair with no counted pixel scores 0, not NaN.
    assert accuracy.d1_all(disparity, np.zeros_like(truth)) == 0.0


def _png(path: Path, value: int | np.ndarray) -> None:
    # Imported here because the DevKit's test environment has no Pillow, and the stage tests below need none.
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.full((*VIEW, 3), value, np.uint8) if np.isscalar(value) else value
    Image.fromarray(pixels).save(path)


def _pfm(path: Path, disparity: np.ndarray) -> None:
    """A little-endian one-channel PFM, which stores its rows from the bottom."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"Pf\n960 540\n-1.0\n" + np.flipud(disparity).astype("<f4").tobytes())


def _test_list(dataset: Path, test_list: str) -> list[np.ndarray]:
    """Three listed test pairs of uniform grey views, and their true disparities. The first truth counts only 10
    pixels; the other two count every pixel."""
    sparse = np.zeros(VIEW, np.float32)
    sparse[:2, :5] = 50.0
    dense = np.full(VIEW, 50.0, np.float32)
    lines = []
    for index, (left, right, truth) in enumerate([(60, 90, sparse), (30, 120, dense), (150, 210, dense)]):
        views = [f"FlyingThings3D/frames_finalpass/TEST/A/000{index}/{view}/0006.png" for view in ("left", "right")]
        disparity = f"FlyingThings3D/disparity/TEST/A/000{index}/left/0006.pfm"
        _png(dataset / views[0], left)
        _png(dataset / views[1], right)
        _pfm(dataset / disparity, truth)
        lines.append(f"{views[0]} {views[1]} {disparity}\n")
    (dataset / test_list).write_text("".join(lines), encoding="utf-8")
    return [sparse, dense, dense]


def _textured_pairs(dataset: Path, count: int) -> list[tuple[str, str, str]]:
    """count listed pairs of distinct textured views, each with a dense true disparity of 50 px."""
    rows, columns = np.indices(VIEW)
    pairs = []
    for index in range(count):
        names = tuple(f"pair{index}/{name}" for name in ("left.png", "right.png", "disparity.pfm"))
        for offset, name in enumerate(names[:2]):
            channels = [rows * 7 + index * 31, columns * 3 + offset * 17, rows + columns + index]
            _png(dataset / name, (np.stack(channels, axis=-1) % 256).astype(np.uint8))
        _pfm(dataset / names[2], np.full(VIEW, 50.0, np.float32))
        pairs.append(names)
    return pairs


def _disparity(frame: np.ndarray) -> list[np.ndarray]:
    """What the device returns, NHWC: a disparity that follows every pixel of both views and their order."""
    disparity = frame[:, : VIEW[1]].sum(axis=-1) - 0.5 * frame[:, VIEW[1] :].sum(axis=-1)
    return [disparity.astype(np.float32).reshape(1, *VIEW, 1)]


def test_each_pair_runs_side_by_side_and_scores_average_over_pairs(
    tmp_path: Path, pyneat_runners: Callable, load_script: Callable[[str], ModuleType]
) -> None:
    runners = pyneat_runners(lambda frame: [next(disparities).reshape(1, *VIEW, 1)])
    accuracy, scene_flow = load_script("accuracy"), load_script("scene_flow")
    dataset = tmp_path / "scene_flow"
    sparse, dense, _ = _test_list(dataset, accuracy.TEST_LIST)
    # The first pair's disparity is 4 px off its 10 counted pixels; the other two are 1 px off every pixel.
    disparities = iter([sparse + 4, dense + 1, dense + 1])
    mpk = tmp_path / "model.tar.gz"
    mpk.touch()

    accuracy.main(
        ["--mpk", f"model={mpk}", "--dataset", f"scene-flow-val={dataset}", "--output", str(tmp_path / "output")]
    )

    # The left view fills the first 960 columns of the frame and the right view the rest, each ImageNet-normalized.
    frames = [frame for (frame,) in runners[0].inputs]
    assert [(frame.shape, frame.dtype) for frame in frames] == [((540, 1920, 3), np.float32)] * 3
    np.testing.assert_allclose(frames[0][0, 959], (60 / 255 - scene_flow.MEAN) / scene_flow.STD, rtol=1e-6)
    np.testing.assert_allclose(frames[0][0, 960], (90 / 255 - scene_flow.MEAN) / scene_flow.STD, rtol=1e-6)
    report = json.loads((tmp_path / "output/model-report.json").read_text(encoding="utf-8"))
    result = report["datasets"]["scene-flow-val"]
    assert (result["split"], result["evaluated_samples"], result["available_samples"]) == ("test", 3, 3)
    # Each pair scores alone: EPE 4, 1 and 1 px, D1-all 100% (4 px is over 3 px and 5% of 50), 0% and 0%. Their mean
    # is 2 px and 33.3%; their median would be 1 px and 0%, and pooling the pixels about 1 px and 0%.
    assert result["metrics"] == pytest.approx({"epe": 2.0, "d1_all": 100 / 3})


def test_queued_disparities_match_synchronous_infer_and_the_fp32_frames(
    tmp_path: Path, pyneat_runners: Callable, load_script: Callable[[str], ModuleType]
) -> None:
    runners = pyneat_runners(_disparity)
    accuracy, inference = load_script("accuracy"), load_script("inference")
    package = tmp_path / "package"
    package.mkdir()
    (package / "lightstereo_s_w16a16_mpk.tar.gz").touch()
    # Two pairs past the queue depth.
    pairs = _textured_pairs(tmp_path, accuracy.QUEUE_DEPTH + 2)

    with inference.LightstereoS(package) as model:
        with contextlib.closing(accuracy.predict(model, tmp_path, pairs)) as predictions:
            queued = list(predictions)
        expected = []
        for pair in pairs:
            left, right = (accuracy.read_view(tmp_path / name) for name in pair[:2])
            expected.append(model.infer(left, right))

    # The queued frames are the frames the FP32 baseline scores, in list order.
    for (received,), pair in zip(runners[0].inputs, pairs, strict=True):
        frame, _ = accuracy.read_pair(tmp_path, pair)
        np.testing.assert_array_equal(received, frame, strict=True)
    assert len(queued) == len(expected)
    for (disparity, truth), synchronous in zip(queued, expected):
        np.testing.assert_array_equal(disparity, synchronous, strict=True)
        np.testing.assert_array_equal(truth, np.full(VIEW, 50.0, np.float32), strict=True)
    assert len({disparity.tobytes() for disparity, _ in queued}) == len(pairs)


def test_baseline_scores_the_onnx_as_accuracy_scores_the_mpk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    baseline = load_script("baseline_accuracy")
    accuracy = baseline.accuracy
    dataset = tmp_path / "scene_flow"
    sparse, dense, _ = _test_list(dataset, accuracy.TEST_LIST)
    outputs = iter([sparse + 4, dense + 1, dense + 1])
    feeds: list[np.ndarray] = []

    class Session:
        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def run(self, names: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            feeds.append(inputs["stereo"])
            return [next(outputs).reshape(1, 1, 540, 960)]

    converted = tmp_path / "converted"
    converted.mkdir()
    (converted / "model.onnx").touch()
    opened = []
    monkeypatch.setattr(baseline.onnx_baseline, "open_session", lambda graph: opened.append(graph.name) or Session())
    output = tmp_path / "results"

    baseline.main(["--model-dir", str(converted), "--dataset", f"scene-flow-val={dataset}", "--output", str(output)])

    # The ONNX takes the frame channels-first, the layout surgery.py exports: [1, 3, 540, 1920].
    assert [feed.shape for feed in feeds] == [(1, 3, 540, 1920)] * 3
    scene_flow = load_script("scene_flow")
    np.testing.assert_allclose(feeds[0][0, :, 0, 960], (90 / 255 - scene_flow.MEAN) / scene_flow.STD, rtol=1e-6)
    # The same disparities score as test_each_pair_runs_side_by_side_and_scores_average_over_pairs scores them.
    assert opened == ["model.onnx"]
    result = json.loads((output / "reference.json").read_text(encoding="utf-8"))
    assert (result["evaluated_samples"], result["available_samples"]) == (3, 3)
    (reference,) = result["reference_metrics"]
    assert reference["metrics"] == pytest.approx({"epe": 2.0, "d1_all": 100 / 3}, abs=1e-4)


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert accuracy["datasets"]["scene-flow-val"]["evaluated_samples"] == 4_370
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
