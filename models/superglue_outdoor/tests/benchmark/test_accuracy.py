from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

K0 = np.array([[300.0, 0.0, 320.0], [0.0, 300.0, 240.0], [0.0, 0.0, 1.0]])
K1 = np.array([[280.0, 0.0, 310.0], [0.0, 280.0, 230.0], [0.0, 0.0, 1.0]])


def _rotation(degrees: tuple[float, float, float]) -> np.ndarray:
    x, y, z = np.radians(degrees)
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _scene(accuracy: ModuleType, seed: int = 0) -> tuple[Any, np.ndarray]:
    """Two images of one 3D scene: image 1 sees image 0's first half of points; the rest are unrelated."""
    rng = np.random.default_rng(seed)
    size = accuracy.KEYPOINTS
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _rotation((2.0, 8.0, -1.0)), [1.0, 0.05, 0.1]
    points = np.c_[rng.uniform(-4, 4, (size, 2)), rng.uniform(8, 16, size)]

    def project(K: np.ndarray, X: np.ndarray) -> np.ndarray:
        x = X @ K.T
        return x[:, :2] / x[:, 2:]

    keypoints0 = project(K0, points)
    keypoints1 = project(K1, points @ T[:3, :3].T + T[:3, 3])
    order = rng.permutation(size // 2)
    seen1 = np.empty_like(keypoints1)
    seen1[order] = keypoints1[: size // 2]
    seen1[size // 2 :] = rng.uniform([0, 0], [640, 480], (size - size // 2, 2))
    descriptors = rng.normal(size=(2, size, accuracy.DESCRIPTOR_SIZE))
    descriptors /= np.linalg.norm(descriptors, axis=-1, keepdims=True)
    images = accuracy.Images(
        names=["a/0.jpg", "a/1.jpg"],
        rotations=np.zeros(2, np.int64),
        keypoints=np.stack([keypoints0, seen1]).astype(np.float32),
        scores=rng.uniform(0, 1, (2, size)).astype(np.float32),
        descriptors=descriptors.astype(np.float32),
        counts=np.full(2, size),
    )
    pairs = accuracy.Pairs(
        images=np.array([[0, 1]] * accuracy.PAIRS, np.int32),
        intrinsics=np.array([[K0, K1]] * accuracy.PAIRS),
        poses=np.array([T] * accuracy.PAIRS),
        usable=np.ones(accuracy.PAIRS, bool),
    )
    truth = np.full(size, -1)
    truth[: size // 2] = order
    return accuracy.Dataset(images, pairs), truth


def _couplings(accuracy: ModuleType, truth: np.ndarray) -> np.ndarray:
    """Couplings that pair each image-0 keypoint with truth[i] and leave the others to the dustbin."""
    couplings = np.zeros((accuracy.KEYPOINTS + 1, accuracy.KEYPOINTS + 1), np.float32)
    rows = np.flatnonzero(truth >= 0)
    couplings[rows, truth[rows]] = 12.0
    return couplings


def test_pose_auc_integrates_the_recall_curve(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")

    assert accuracy.pose_auc([0.0] * 10) == [1.0, 1.0, 1.0]
    assert accuracy.pose_auc([np.inf] * 10) == [0.0, 0.0, 0.0]
    # Half the pairs exact, half failed: half the area at every threshold.
    np.testing.assert_allclose(accuracy.pose_auc([0.0, np.inf] * 5), [0.5, 0.5, 0.5])
    # One pair with a 5-degree error: recall ramps from 0 to 1 over the first 5 degrees, then stays at 1. As in
    # SuperGlue's pose_auc, an error equal to the threshold does not count yet at that threshold.
    np.testing.assert_allclose(accuracy.pose_auc([5.0]), [0.0, 0.75, 0.875])


def test_true_correspondences_have_no_epipolar_error(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    dataset, truth = _scene(accuracy)
    rows = np.flatnonzero(truth >= 0)
    points0 = dataset.images.keypoints[0][rows].astype(np.float64)
    points1 = dataset.images.keypoints[1][truth[rows]].astype(np.float64)
    pose = dataset.pairs.poses[0]

    errors = accuracy.epipolar_errors(points0, points1, pose, K0, K1)
    wrong = accuracy.epipolar_errors(points0, np.roll(points1, 1, axis=0), pose, K0, K1)

    assert (errors < 1e-8).all()
    assert (wrong > accuracy.EPIPOLAR_THRESHOLD).mean() > 0.9


def test_pose_error_takes_the_larger_angle(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    T = np.eye(4)
    T[:3, 3] = [1.0, 0.0, 0.0]

    assert accuracy.pose_error(T, np.eye(3), np.array([1.0, 0.0, 0.0])) == pytest.approx(0.0, abs=1e-6)
    # The sign of the translation is ambiguous in the essential matrix: -t counts as exact.
    assert accuracy.pose_error(T, np.eye(3), np.array([-1.0, 0.0, 0.0])) == pytest.approx(0.0, abs=1e-6)
    assert accuracy.pose_error(
        T, _rotation((0.0, 0.0, 7.0)), np.array([1.0, np.tan(np.radians(3)), 0.0])
    ) == pytest.approx(7.0)


def test_score_pair_recovers_the_true_pose(load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("cv2")
    accuracy = load_script("accuracy")
    dataset, truth = _scene(accuracy)

    matches = accuracy.SuperglueOutdoor.sinkhorn_matches(_couplings(accuracy, truth))

    scores = accuracy.score_pair(matches, dataset, 0)

    assert scores["matches"] == accuracy.KEYPOINTS // 2
    assert scores["precision"] == 1.0
    assert scores["matching_score"] == 0.5
    assert scores["pose_error"] < 0.5


def test_evaluate_reports_auc_precision_and_matching_score(load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("cv2")
    accuracy = load_script("accuracy")
    dataset, truth = _scene(accuracy)
    outputs = iter([_couplings(accuracy, truth), np.zeros((accuracy.KEYPOINTS + 1,) * 2, np.float32)])

    def infer(a: Any, b: Any):
        return accuracy.SuperglueOutdoor.sinkhorn_matches(next(outputs))

    metrics, totals = accuracy.evaluate(dataset, [0, 1], infer)

    assert set(metrics) == {"pose_auc_5", "pose_auc_10", "pose_auc_20", "match_precision", "matching_score"}
    # One exact pose and one failed pair.
    assert 0.45 < metrics["pose_auc_5"] <= 0.5 and metrics["pose_auc_20"] <= 0.5
    assert metrics["match_precision"] == 0.5 and metrics["matching_score"] == 0.25
    assert totals == {"matches": accuracy.KEYPOINTS / 4}


@pytest.mark.parametrize("scorers", [1, 2])
def test_each_pair_keeps_its_own_scores_with_any_number_of_scorer_threads(
    scorers: int, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    pytest.importorskip("cv2")
    accuracy = load_script("accuracy")
    dataset, truth = _scene(accuracy)
    # Seven pairs, more than either queue holds, each with its own number of matches.
    match_counts = [100, 250, 0, 200, 50, 256, 150]
    couplings = [_couplings(accuracy, np.where(np.arange(len(truth)) < count, truth, -1)) for count in match_counts]
    outputs = iter(couplings)
    monkeypatch.setattr(accuracy, "SCORERS", scorers)

    def infer(a: Any, b: Any):
        return accuracy.SuperglueOutdoor.sinkhorn_matches(next(outputs))

    scores = list(accuracy.pair_scores(dataset, range(7), infer))

    assert [score["matches"] for score in scores] == match_counts
    expected = [accuracy.SuperglueOutdoor.sinkhorn_matches(values) for values in couplings]
    assert scores == [accuracy.score_pair(matches, dataset, pair) for pair, matches in enumerate(expected)]


def test_matcher_inputs_normalize_keypoints_by_the_input_size(load_script):
    accuracy = load_script("accuracy")
    calibration = load_script("calibration")
    dataset, _ = _scene(accuracy)
    images = dataset.images

    inputs = accuracy.SuperglueOutdoor.matcher_inputs(images.features(0), images.features(1))

    assert list(accuracy.SuperglueOutdoor.INPUTS) == list(calibration.INPUT_SHAPES)
    assert [value.shape for value in inputs] == list(calibration.INPUT_SHAPES.values())
    for side in range(2):
        points, scores, descriptors = inputs[3 * side : 3 * side + 3]
        np.testing.assert_array_equal(points[0, 0], calibration.normalized(images.keypoints[side]))
        np.testing.assert_array_equal(scores[0, 0, :, 0], images.scores[side])
        np.testing.assert_array_equal(descriptors[0, 0], images.descriptors[side])


# A pinhole camera for SuperPoint's 640 x 480 input; the dataset's images are twice that size.
K_INPUT = np.array([[400.0, 0.0, 319.5], [0.0, 400.0, 239.5], [0.0, 0.0, 1.0]])


def _write_superpoint(accuracy: ModuleType, root: Path, images: Any, pose: np.ndarray, counts=(512, 512)) -> Path:
    """A yfcc100m-keypoints val directory: two images' stored keypoints, annotations/images.txt and
    annotations/pairs_val.txt holding 4000 copies of their pair, with intrinsics of the 1280 x 960 originals."""
    directory = root / "yfcc100m-keypoints-val"
    (directory / "annotations").mkdir(parents=True)
    rows = []
    for side, count in enumerate(counts):
        stem = directory / "val" / "a" / str(side)
        stem.mkdir(parents=True)
        np.save(stem / "keypoints.npy", images.keypoints[side][:count])
        np.save(stem / "scores.npy", images.scores[side][:count])
        np.save(stem / "descriptors.npy", images.descriptors[side][:count])
        rows.append(f"a/{side}.jpg 1280 960 0 {count}")
    (directory / accuracy.IMAGES_FILE).write_text("\n".join(rows) + "\n", encoding="utf-8")
    original = np.diag([2.0, 2.0, 1.0]) @ K_INPUT
    values = ["0", "0", *(f"{v:.6f}" for v in [*original.ravel(), *original.ravel(), *pose.ravel()])]
    line = " ".join(["a/0.jpg", "a/1.jpg", *values])
    (directory / accuracy.PAIRS_FILE).write_text((line + "\n") * accuracy.PAIRS, encoding="utf-8")
    manifest = {"id": "yfcc100m-keypoints", "variant": "val", "keypoints": accuracy.KEYPOINTS}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


@pytest.mark.parametrize("case", ["valid", "short"])
def test_load_dataset_joins_stored_keypoints_and_ground_truth(
    case: str, tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    accuracy = load_script("accuracy")
    scene, _ = _scene(accuracy)
    pose = scene.pairs.poses[0]
    counts = (512, 100) if case == "short" else (512, 512)
    directory = _write_superpoint(accuracy, tmp_path, scene.images, pose, counts)

    loaded = accuracy.load_dataset(directory)
    assert loaded.pairs.images.shape == (accuracy.PAIRS, 2) and (loaded.pairs.images == [0, 1]).all()
    # The 1280 x 960 originals' intrinsics, scaled by half onto SuperPoint's input, give the input camera again.
    np.testing.assert_allclose(loaded.pairs.intrinsics[0], [K_INPUT, K_INPUT], atol=1e-5)
    np.testing.assert_allclose(loaded.pairs.poses[123], pose, atol=1e-5)
    if case == "short":
        # An image with fewer than 512 keypoints is padded, and every pair holding it is left out.
        assert loaded.images.counts.tolist() == [accuracy.KEYPOINTS, 100] and not loaded.pairs.usable.any()
    else:
        np.testing.assert_array_equal(loaded.images.keypoints, scene.images.keypoints)
        assert loaded.pairs.usable.all()


def test_intrinsics_follow_the_resize_and_a_quarter_turn(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    # A 2000x1000 image resized to 1600x800, then rotated a quarter turn to 800x1600, as match_pairs.py does.
    K = np.array([[1000.0, 0.0, 999.5], [0.0, 1000.0, 499.5], [0.0, 0.0, 1.0]])

    mapped = accuracy.image_intrinsics(K, (2000, 1000), (800, 1600), 1)

    # Scaled by 0.8: f = 800, cx = 799.6, cy = 399.6; the quarter turn swaps the axes and mirrors x in the width.
    np.testing.assert_allclose(mapped, [[800.0, 0.0, 399.6], [0.0, 800.0, 1600 - 1 - 799.6], [0.0, 0.0, 1.0]])


def test_a_stretched_quarter_turn_scales_the_original_axes(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    # A 640x480 image stretched to 480x640, then rotated a quarter turn to the 640x480 input.
    K = np.array([[500.0, 0.0, 319.5], [0.0, 500.0, 239.5], [0.0, 0.0, 1.0]])

    mapped = accuracy.image_intrinsics(K, (640, 480), (640, 480), 1)

    # x scales by 480/640 (fx = 375, cx = 239.625), y by 640/480 (fy = 666.67, cy = 319.33); then the turn.
    np.testing.assert_allclose(mapped, [[2000 / 3, 0.0, 958 / 3], [0.0, 375.0, 480 - 1 - 239.625], [0.0, 0.0, 1.0]])


@pytest.mark.parametrize("spread", [3.0, 400.0])
def test_sinkhorn_matches_equal_the_log_transport_extraction(
    spread: float, load_script: Callable[[str], ModuleType]
) -> None:
    pytest.importorskip("cv2")
    accuracy = load_script("accuracy")
    rng = np.random.RandomState(5)
    # 64 keypoints a side, 40 true matches; a spread of 400 underflows the linear domain and takes the log path.
    # The linear path runs in float32, so its scores agree to float32 precision.
    couplings = rng.normal(0, 1, (65, 65)) * spread / 10
    couplings[np.arange(40), rng.permutation(64)[:40]] += spread
    matcher = accuracy.SuperglueOutdoor
    transport = matcher._log_sinkhorn(couplings)[:-1, :-1]
    columns = transport.argmax(1)
    scores = np.exp(transport.max(1))
    valid = (transport.argmax(0)[columns] == np.arange(len(columns))) & (scores > 0.2)

    result = matcher.sinkhorn_matches(couplings)

    np.testing.assert_array_equal(result.indices, np.column_stack((np.flatnonzero(valid), columns[valid])))
    np.testing.assert_allclose(result.scores, scores[valid], rtol=1e-5, atol=0)


def _onnx_layout(couplings: np.ndarray) -> np.ndarray:
    """The ONNX's [1, j, 1, i] output for an [i, j] couplings matrix."""
    return np.ascontiguousarray(couplings.T).reshape(1, couplings.shape[1], 1, couplings.shape[0])


def test_fp32_baseline_reads_the_onnx_couplings_transposed(load_script: Callable[[str], ModuleType]) -> None:
    baseline = load_script("fp32_baseline_accuracy")
    size = baseline.COUPLINGS
    couplings = np.arange(size * size, dtype=np.float32).reshape(size, size)

    np.testing.assert_array_equal(baseline.couplings_from_onnx(_onnx_layout(couplings)), couplings)


def test_accuracy_scores_a_seeded_sample_of_the_usable_pairs(tmp_path, monkeypatch, load_script):
    pytest.importorskip("cv2")
    monkeypatch.setitem(sys.modules, "models.superpoint.scripts.inference", None)
    script = load_script("accuracy")
    dataset, truth = _scene(script)
    dataset.pairs.usable[0] = False
    # The seeded draw picks pair 3459. Only that pair sees the true correspondences.
    dataset.pairs.images[:] = [1, 0]
    dataset.pairs.images[3459] = [0, 1]
    monkeypatch.setattr(script, "load_dataset", lambda directory: dataset)
    reports = []
    monkeypatch.setattr(
        script.model_report,
        "from_accuracy",
        lambda datasets: reports.append(datasets) or SimpleNamespace(save=lambda output: None),
    )
    archive = tmp_path / "model.tar.gz"
    archive.touch()
    output = _couplings(script, truth).reshape(1, 513, 513)
    runner = sys.modules["pyneat"].Model.return_value.build.return_value
    runner.run.return_value = [SimpleNamespace(to_numpy=lambda copy: output)]

    script.main(["--mpk", f"model={archive}", "--dataset", f"{script.DATASET}=data", "--output", "out", "--limit", "1"])

    runner.run.assert_called_once()
    report = reports[0][script.DATASET]
    assert (report["evaluated_samples"], report["available_samples"]) == (1, 3999)
    assert report["details"]["skipped_pairs"] == 1
    assert report["metrics"]["match_precision"] == 1.0


def test_fp32_baseline_scores_the_onnx_as_accuracy_scores_the_mpk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    pytest.importorskip("cv2")
    monkeypatch.setitem(sys.modules, "pyneat", None)
    baseline = load_script("fp32_baseline_accuracy")
    accuracy = baseline.accuracy
    dataset, truth = _scene(accuracy)
    couplings = _couplings(accuracy, truth)
    feeds = []

    class Session:
        def __init__(self, path: str, providers: list[str]) -> None:
            pass

        def get_inputs(self) -> list[Any]:
            return [type("Input", (), {"name": name}) for name in accuracy.SuperglueOutdoor.INPUTS]

        def run(self, outputs: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            feeds.append({name: value.shape for name, value in inputs.items()})
            return [_onnx_layout(couplings)]

    monkeypatch.setitem(sys.modules, "onnxruntime", type("onnxruntime", (), {"InferenceSession": Session}))
    monkeypatch.setattr(accuracy, "load_dataset", lambda directory: dataset)
    output = tmp_path / "fp32-baseline.json"

    baseline.main(
        ["--onnx", "model.onnx", "--dataset", f"{accuracy.DATASET}=data", "--output", str(output), "--limit", "1"]
    )

    # A --limit 1 run scores the seeded draw from the usable pairs, as accuracy.py does.
    expected, _ = accuracy.evaluate(dataset, [3458], lambda a, b: accuracy.SuperglueOutdoor.sinkhorn_matches(couplings))
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result == {"pairs": 1, "metrics": {name: round(value, 4) for name, value in expected.items()}}
    assert feeds == [
        {
            "keypoints0": (1, 2, 1, 512),
            "scores0": (1, 1, 1, 512),
            "descriptors0": (1, 256, 1, 512),
            "keypoints1": (1, 2, 1, 512),
            "scores1": (1, 1, 1, 512),
            "descriptors1": (1, 256, 1, 512),
        }
    ]


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["yfcc100m-keypoints-val"]["evaluated_samples"] == 3978


def test_cli_prints_the_matches_of_the_paired_extractors_features(
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    monkeypatch.delitem(sys.modules, "models.superpoint.scripts.inference", raising=False)
    script = load_script("inference")
    pyneat = sys.modules["pyneat"]
    extractor_dir = tmp_path / "extractor"
    extractor_dir.mkdir()
    (extractor_dir / "superpoint_w16a16_mpk.tar.gz").touch()
    package = tmp_path / "matcher"
    package.mkdir()
    (package / "superglue_outdoor_w8a8_mixed_mpk.tar.gz").touch()
    images = [tmp_path / "a.png", tmp_path / "b.png"]
    for path, value in zip(images, (20, 70), strict=True):
        assert cv2.imwrite(str(path), np.full((10, 12, 3), value, np.uint8))
    # SuperPoint scores image A's keypoints 0.2 and image B's 0.7.
    results = []
    for value in (20, 70):
        decoded = MagicMock()
        decoded.keypoints.to_numpy.return_value = np.full((512, 2), value, np.float32)
        decoded.scores.to_numpy.return_value = np.full(512, value / 100, np.float32)
        decoded.descriptors.to_numpy.return_value = np.full((512, 256), 1 / 16, np.float32)
        results.append([decoded])
    pyneat.decode_superpoint.side_effect = results
    pyneat.Tensor.from_numpy.side_effect = lambda array, copy: array
    couplings = np.zeros((1, 513, 513), np.float32)
    couplings[0, 3, 10] = 12.0
    extractor, matcher = MagicMock(), MagicMock()
    matcher.build.return_value.run.return_value = [SimpleNamespace(to_numpy=lambda copy: couplings)]
    pyneat.Model.side_effect = lambda path, options: extractor if Path(path).parent == extractor_dir else matcher

    args = ["--model-package-dir", str(extractor_dir), str(package), "--input", *map(str, images)]
    assert script.main(args) == 0

    # Keypoint 3 of A matches keypoint 10 of B.
    assert capsys.readouterr().out == "matches=1\n"
    options = pyneat.Model.call_args_list[0].args[1]
    assert (options.top_k, options.superpoint.profile) == (512, pyneat.SuperPointProfile.LightGlueV1)
    first, second = extractor.build.return_value.run.call_args_list
    assert first.args[0][0].mean() < second.args[0][0].mean()
    tensors = matcher.build.return_value.run.call_args.args[0]
    np.testing.assert_allclose(tensors[1], 0.2)
    np.testing.assert_allclose(tensors[4], 0.7)
