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

SHIFT = np.array([[1.0, 0.0, 12.0], [0.0, 1.0, -7.0], [0.0, 0.0, 1.0]])


def _features(accuracy: ModuleType, count: int = 300, seed: int = 0) -> tuple[tuple, tuple]:
    """Image-0 keypoints on a coarse grid and their exact images under SHIFT, with matching unit descriptors."""
    rng = np.random.default_rng(seed)
    cells = rng.permutation(30 * 20)[:count]
    keypoints0 = np.stack([cells % 30 * 20 + 30, cells // 30 * 20 + 30], axis=1).astype(np.float32)
    keypoints1 = accuracy.project(keypoints0, SHIFT).astype(np.float32)
    descriptors = rng.normal(size=(count, 256)).astype(np.float32)
    descriptors /= np.linalg.norm(descriptors, axis=1, keepdims=True)
    scores = np.ones(count, np.float32)
    return (keypoints0, scores, descriptors), (keypoints1, scores, descriptors.copy())


def test_repeatability_counts_keypoints_both_images_see(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    (keypoints0, _, _), (keypoints1, _, _) = _features(accuracy)

    assert accuracy.repeatability(keypoints0, keypoints1, SHIFT) == 1.0
    # Moving half of image 1's keypoints 4 pixels away halves the repeated share.
    moved = keypoints1.copy()
    moved[::2] += [4, 0]
    assert accuracy.repeatability(keypoints0, moved, SHIFT) == pytest.approx(0.5, abs=0.01)
    # A keypoint the other image cannot see does not count either way.
    outside = np.vstack([keypoints0, [[635, 5]]])
    assert accuracy.repeatability(outside, keypoints1, SHIFT) == 1.0


@pytest.mark.parametrize("wrong", [0, 60])
def test_score_pair_follows_the_homography(wrong: int, load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("cv2")
    accuracy = load_script("accuracy")
    features0, (keypoints1, scores1, descriptors1) = _features(accuracy)
    # Swap the first `wrong` image-1 descriptors pairwise: their nearest neighbours land on the wrong keypoints, and
    # RANSAC still finds the homography from the rest.
    descriptors1 = descriptors1.copy()
    descriptors1[:wrong] = descriptors1[:wrong].reshape(-1, 2, 256)[:, ::-1].reshape(-1, 256)

    scores = accuracy.score_pair(features0, (keypoints1, scores1, descriptors1), SHIFT)

    assert scores == {"keypoint_repeatability": 1.0, "homography_accuracy": 1.0, "keypoints": 300}


def test_homography_must_put_the_corners_within_the_tolerance(load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("cv2")
    accuracy = load_script("accuracy")
    (keypoints0, _, _), (keypoints1, _, _) = _features(accuracy)

    assert accuracy.homography_correct(keypoints0, keypoints1, SHIFT)
    assert not accuracy.homography_correct(keypoints0, keypoints1 + [5, 0], SHIFT)
    assert not accuracy.homography_correct(keypoints0[:3], keypoints1[:3], SHIFT)


def _write_sequence(directory: Path, size: tuple[int, int], dot: tuple[int, int], shift: tuple[int, int]) -> None:
    """An HPatches-style sequence: a white dot at `dot` in image 1, moved by `shift` in images 2 to 6, and H_1_k."""
    cv2 = pytest.importorskip("cv2")
    directory.mkdir(parents=True)
    for index in range(1, 7):
        image = np.zeros((*size, 3), np.uint8)
        offset = (0, 0) if index == 1 else shift
        cv2.circle(image, (dot[0] + offset[0], dot[1] + offset[1]), 6, (255, 255, 255), -1)
        assert cv2.imwrite(str(directory / f"{index}.ppm"), image)
        if index > 1:
            matrix = np.array([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1]], float)
            np.savetxt(directory / f"H_1_{index}", matrix)


def test_load_sequence_rescales_each_homography_to_the_model_input(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    accuracy = load_script("accuracy")
    _write_sequence(tmp_path / "v_dot", size=(300, 500), dot=(200, 120), shift=(40, -20))

    reference, targets = accuracy.load_sequence(tmp_path / "v_dot")

    def centre(frame: np.ndarray) -> np.ndarray:
        values = load_script("keypoints").preprocess(frame)
        ys, xs = np.nonzero(values > 0.5 * values.max())
        return np.array([[xs.mean(), ys.mean()]])

    assert reference.shape == (300, 500, 3) and len(targets) == 5
    for target, matrix in targets:
        np.testing.assert_allclose(accuracy.project(centre(reference), matrix), centre(target), atol=1.5)


def test_prefetched_sequences_stay_in_sample_order(load_script):
    accuracy = load_script("accuracy")
    sample = list(reversed(range(11)))

    assert list(accuracy.prefetched(str, sample)) == [str(index) for index in sample]


def test_load_dataset_needs_every_val_sequence(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    (tmp_path / "val" / "i_only").mkdir(parents=True)

    with pytest.raises(SystemExit, match="expected 106 val sequences"):
        accuracy.load_dataset(tmp_path, None)


@pytest.fixture
def pyneat(load_script, monkeypatch):
    pytest.importorskip("cv2")
    module = MagicMock()
    module.__version__ = "test"
    monkeypatch.setitem(sys.modules, "pyneat", module)
    return module


@pytest.fixture
def model_package_dir(tmp_path):
    (tmp_path / "superpoint_open_w8a8_mpk.tar.gz").touch()
    return tmp_path


def _decoded(keypoints, scores, descriptors):
    points = MagicMock()
    for tensor, values in zip((points.keypoints, points.scores, points.descriptors), (keypoints, scores, descriptors)):
        tensor.to_numpy.side_effect = lambda *, copy, data=values: np.array(data, copy=copy)
    return points


def test_accuracy_scores_the_native_demo_predictions_on_each_frame(model_package_dir, pyneat, load_script, monkeypatch):
    accuracy = load_script("accuracy")
    directory = model_package_dir / "val" / "v_dot"
    _write_sequence(directory, (32, 48), (22, 16), (0, 0))
    monkeypatch.setattr(accuracy, "SEQUENCES", 1)
    points, _ = _features(accuracy)
    pyneat.decode_superpoint.return_value = [_decoded(*points)]
    mpk = model_package_dir / "superpoint_open_w8a8_mpk.tar.gz"
    output = model_package_dir / "report"

    accuracy.main(["--mpk", f"model={mpk}", "--dataset", f"hpatches-val={model_package_dir}", "--output", str(output)])

    options = pyneat.ModelOptions.return_value
    assert options.decode_type is pyneat.BoxDecodeType.SuperPoint
    assert options.superpoint.profile is pyneat.SuperPointProfile.MagicLeapDemoV1
    assert options.top_k == 1_000
    report = json.loads((output / "model-report.json").read_text())
    dataset = report["datasets"]["hpatches-val"]
    assert dataset["metrics"] == {"keypoint_repeatability": 1.0, "homography_accuracy": 1.0}
    assert dataset["evaluated_samples"] == 5


def test_cli_prints_the_count_for_one_image(model_package_dir, pyneat, load_script, capsys):
    cv2 = pytest.importorskip("cv2")
    points, _ = _features(load_script("accuracy"), count=7)
    pyneat.decode_superpoint.return_value = [_decoded(*points)]
    path = model_package_dir / "frame.png"
    # Larger than the class's default 1280x720 limit.
    rgb = np.full((900, 1600, 3), [5, 6, 90], np.uint8)
    assert cv2.imwrite(str(path), rgb[:, :, ::-1])
    inference = load_script("inference")
    args = ["--model-package-dir", str(model_package_dir), "--input", str(path)]

    assert inference.main(args) == 0

    assert capsys.readouterr().out == "Keypoints: 7\n"
    # 0.299 * 5 + 0.587 * 6 + 0.114 * 90 is 15.3. Neat's own conversion would keep the red 5.
    gray = pyneat.Tensor.from_numpy.call_args
    np.testing.assert_array_equal(gray.args[0], np.full((900, 1600), 15, np.uint8), strict=True)
    assert gray.kwargs["image_format"] is pyneat.PixelFormat.GRAY8
    options = pyneat.ModelOptions.return_value
    assert options.top_k == 1_000
    assert (options.preprocess.input_max_width, options.preprocess.input_max_height) == (1600, 900)


def test_infer_rejects_a_frame_over_its_limits(model_package_dir, pyneat, load_script):
    extractor = load_script("inference").SuperpointOpen(model_package_dir, max_frame_width=64, max_frame_height=48)

    with pytest.raises(ValueError, match="65x48 exceeds the configured 64x48"):
        extractor.infer(np.zeros((48, 65, 3), np.uint8))

    pyneat.Model.return_value.build.assert_not_called()


def test_a_score_threshold_replaces_the_profiles_own(model_package_dir, pyneat, load_script):
    options = pyneat.ModelOptions.return_value
    options.score_threshold = "profile default"
    inference = load_script("inference")

    inference.SuperpointOpen(model_package_dir)
    assert options.score_threshold == "profile default"

    inference.SuperpointOpen(model_package_dir, top_k=512, score_threshold=0.0005)
    assert options.score_threshold == 0.0005


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_extractor_rejects_a_score_threshold_outside_0_to_1(model_package_dir, pyneat, load_script, threshold):
    with pytest.raises(ValueError, match="score_threshold must be between 0 and 1"):
        load_script("inference").SuperpointOpen(model_package_dir, score_threshold=threshold)


@pytest.mark.parametrize("limit", [0, 4097])
def test_extractor_rejects_a_limit_neat_cannot_resize(model_package_dir, pyneat, load_script, limit):
    with pytest.raises(ValueError, match="max_frame_height must be from 1 to 4096"):
        load_script("inference").SuperpointOpen(model_package_dir, max_frame_height=limit)


def test_evaluate_scores_each_target_against_image_1(load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("cv2")
    accuracy = load_script("accuracy")
    features0, features1 = _features(accuracy)
    empty = (np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros((0, 256), np.float32))
    outputs = {"reference": features0, "match": features1, "empty": empty}
    sequences = [("reference", [("match", SHIFT), ("empty", SHIFT)])]

    metrics, keypoints = accuracy.evaluate(iter(sequences), 1, lambda name: outputs[name])

    assert metrics == {"keypoint_repeatability": 0.5, "homography_accuracy": 0.5}
    assert keypoints == 225.0


def _sequences(accuracy: ModuleType) -> tuple[list, dict]:
    """Three sequences of two targets each, whose pairs score differently, and each image's features by name."""
    outputs, sequences = {}, []
    for sequence in range(3):
        features0, (keypoints1, scores1, descriptors1) = _features(accuracy, seed=sequence)
        outputs[f"reference{sequence}"] = features0
        outputs[f"match{sequence}"] = (keypoints1, scores1, descriptors1)
        # Moving every keypoint 5 pixels fails both metrics on the second target.
        outputs[f"moved{sequence}"] = (keypoints1 + [5, 0], scores1, descriptors1)
        sequences.append((f"reference{sequence}", [(f"match{sequence}", SHIFT), (f"moved{sequence}", SHIFT.copy())]))
    return sequences, outputs


def test_evaluate_scores_the_same_pairs_as_the_serial_loop(load_script):
    pytest.importorskip("cv2")
    accuracy = load_script("accuracy")
    sequences, outputs = _sequences(accuracy)
    serial = [
        accuracy.score_pair(outputs[reference], outputs[target], matrix)
        for reference, targets in sequences
        for target, matrix in targets
    ]
    metrics, keypoints = accuracy.evaluate(iter(sequences), len(sequences), lambda name: outputs[name])

    assert metrics == {name: float(np.mean([row[name] for row in serial])) for name in accuracy.METRICS}
    assert metrics == {"keypoint_repeatability": 0.5, "homography_accuracy": 0.5}
    assert keypoints == round(float(np.mean([row["keypoints"] for row in serial])), 1)


def _heads(points: list[tuple[int, int, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Raw heads whose demo score map peaks at each (x, y) with the given probability, and random descriptors."""
    logits = np.full((65, 60, 80), -20.0, np.float32)
    logits[64] = 0.0
    for x, y, probability in points:
        logits[(y % 8) * 8 + x % 8, y // 8, x // 8] = np.log(probability / (1 - probability))
    return logits, np.random.default_rng(0).normal(size=(256, 60, 80)).astype(np.float32)


def test_baseline_decodes_like_the_magic_leap_demo(load_script: Callable[[str], ModuleType]) -> None:
    baseline = load_script("baseline_accuracy")
    # Two strong points 4 pixels apart in neighbouring cells, a weak one below the threshold, and one inside the
    # 4-pixel border.
    logits, descriptors = _heads([(100, 100, 0.9), (104, 100, 0.6), (300, 200, 0.01), (2, 50, 0.9)])

    keypoints, scores, unit = baseline.decode(logits, descriptors)

    assert keypoints.tolist() == [[100, 100]]
    assert scores[0] == pytest.approx(0.9, abs=1e-3)
    np.testing.assert_allclose(np.linalg.norm(unit, axis=1), 1, rtol=1e-5)


def test_baseline_scores_the_onnx_as_accuracy_scores_the_mpk(load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("cv2")
    baseline = load_script("baseline_accuracy")
    accuracy = baseline.accuracy
    heads = _heads([(100 + 40 * column, 80 + 40 * row, 0.9) for row in range(8) for column in range(10)])
    feeds = []

    def run(outputs: list[str], inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        np.testing.assert_array_equal(inputs["image"], np.float32(0.587))
        feeds.append((outputs, {name: value.shape for name, value in inputs.items()}))
        return [heads[0][None], heads[1][None]]

    reference = np.full((32, 64, 3), [0, 255, 0], dtype=np.uint8)
    sequence = (reference, [(reference, np.eye(3))] * 5)

    metrics, keypoints = accuracy.evaluate(iter([sequence]), 1, baseline.features(SimpleNamespace(run=run)))

    expected = accuracy.evaluate(iter([sequence]), 1, lambda image: baseline.decode(*heads))
    assert (metrics, keypoints) == expected
    assert metrics == {"keypoint_repeatability": 1.0, "homography_accuracy": 1.0}
    assert feeds == [(["logits", "descriptors"], {"image": (1, 1, accuracy.HEIGHT, accuracy.WIDTH)})] * 6


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["hpatches-val"]["evaluated_samples"] == 530
