from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

# Ground truth for a pairs line: two identity intrinsics and a pose that moves one unit along x.
GROUND_TRUTH = " ".join(["1 0 0 0 1 0 0 0 1"] * 2 + ["1 0 0 1 0 1 0 0 0 0 1 0 0 0 0 1"])


def _write_val(root: Path, images: int) -> Path:
    """A yfcc100m-superpoint-open val directory of 512-keypoint images, spread over the 640x480 input, and pairs of
    consecutive images."""
    names = [f"s/{index}.jpg" for index in range(images)]
    keypoints = np.stack(np.meshgrid(np.linspace(20, 620, 32), np.linspace(20, 460, 16)), -1).reshape(512, 2)
    # Each image sees the points further right, the nearer ones by more, so that every pair has a pose to estimate.
    step = np.stack([1 + np.arange(512) % 3 / 2, np.zeros(512)], -1)
    for index, name in enumerate(names):
        directory = root / "val" / Path(name).with_suffix("")
        directory.mkdir(parents=True)
        np.save(directory / "keypoints.npy", (keypoints + index * step).astype(np.float32))
        np.save(directory / "descriptors.npy", np.full((512, 256), 1 / 16, np.float32))
    (root / "annotations").mkdir()
    rows = [f"{name} 1280 960 0 512" for name in names]
    (root / "annotations" / "images.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    pairs = [f"{first} {second} 0 0 {GROUND_TRUTH}" for first, second in zip(names, names[1:])]
    (root / "annotations" / "pairs_val.txt").write_text("\n".join(pairs) + "\n", encoding="utf-8")
    return root


def _write_val_with_two_usable_pairs(root: Path) -> Path:
    """Four images in three pairs, where the last image has 511 keypoints, so only the first two pairs are usable."""
    images = _write_val(root, 4) / "annotations" / "images.txt"
    rows = images.read_text(encoding="utf-8").replace("s/3.jpg 1280 960 0 512", "s/3.jpg 1280 960 0 511")
    images.write_text(rows, encoding="utf-8")
    return root


def _diagonal(matches: int = 512) -> np.ndarray:
    """An assignment in which each of the first keypoints matches the keypoint of the same index."""
    values = np.full((1, 512, 512), 1e-4, np.float32)
    values[0, np.arange(matches), np.arange(matches)] = 0.9
    return values


def test_ground_truth_and_images_read_every_value(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("accuracy")
    root = _write_val(tmp_path / "yfcc100m-superpoint-open-val", 2)
    pairs_file = root / "annotations" / "pairs_val.txt"

    ((pair, truth),) = script.read_ground_truth(root).items()
    assert (pair.name0, pair.name1) == ("s/0.jpg", "s/1.jpg")
    np.testing.assert_array_equal(truth.intrinsics0, np.eye(3))
    np.testing.assert_array_equal(truth.pose, [[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    assert script.read_images(root)["s/0.jpg"] == script.Image(1280, 960, 0)
    pairs_file.write_text(pairs_file.read_text(encoding="utf-8").strip() + " 7", encoding="utf-8")
    with pytest.raises(ValueError, match="39 fields"):
        script.read_ground_truth(root)


def test_mpk_argument_names_exactly_the_model_component(load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("accuracy")

    assert script.parse_mpks(["model=/data/lightglue_mpk.tar.gz"]) == Path("/data/lightglue_mpk.tar.gz")
    with pytest.raises(SystemExit, match="exactly model=<path>"):
        script.parse_mpks(["matcher=/data/lightglue_mpk.tar.gz"])


def test_pose_auc_integrates_the_recall_of_the_pose_errors(load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("accuracy")

    # Sorted errors 1, 2, 15 and a failure: recall 1/4, 1/2, 3/4, and 1 only at infinity.
    np.testing.assert_allclose(script.pose_auc([1.0, 2.0, np.inf, 15.0]), [0.4, 0.45, 0.61875])
    assert script.pose_auc([np.inf, np.inf]) == [0.0, 0.0, 0.0]


def _rotation_z(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    return np.asarray([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])


def _rotation_x(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    return np.asarray([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])


def test_pose_error_takes_the_larger_angle_and_either_translation_sign(
    load_script: Callable[[str], ModuleType],
) -> None:
    script = load_script("accuracy")
    truth = np.eye(4)
    truth[:3, 3] = [2.0, 0.0, 0.0]

    assert script.pose_error(truth, np.eye(3), np.asarray([1.0, 0.0, 0.0])) == pytest.approx(0, abs=1e-6)
    assert script.pose_error(truth, np.eye(3), np.asarray([-1.0, 0.0, 0.0])) == pytest.approx(0, abs=1e-6)
    assert script.pose_error(truth, _rotation_z(10), np.asarray([1.0, 0.0, 0.0])) == pytest.approx(10)
    assert script.pose_error(truth, np.eye(3), np.asarray([1.0, 1.0, 0.0])) == pytest.approx(45)


def test_the_pose_estimate_recovers_a_known_relative_pose(load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("accuracy")
    rng = np.random.default_rng(0)
    intrinsics = np.asarray([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    rotation, translation = _rotation_z(5) @ _rotation_x(5), np.asarray([0.4, 0.1, 0.05])
    points = rng.uniform([-2, -2, 4], [2, 2, 8], (200, 3))
    projected0 = points @ intrinsics.T
    projected1 = (points @ rotation.T + translation) @ intrinsics.T
    pixels0, pixels1 = projected0[:, :2] / projected0[:, 2:], projected1[:, :2] / projected1[:, 2:]
    truth = np.eye(4)
    truth[:3, :3], truth[:3, 3] = rotation, translation

    estimate = script.estimate_pose(pixels0, pixels1, intrinsics, intrinsics, 1 / 500)

    assert estimate is not None and script.pose_error(truth, *estimate) < 1
    assert script.estimate_pose(pixels0[:4], pixels1[:4], intrinsics, intrinsics, 1 / 500) is None


def test_the_ransac_threshold_is_a_pixel_of_the_stretched_input(load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("accuracy")
    intrinsics = np.asarray([[1000.0, 0, 640], [0, 1000.0, 480], [0, 0, 1]])
    truth = script.GroundTruth(intrinsics, intrinsics, np.eye(4))
    # A 1280x960 image stretches to 640x480 at half its size, so its focal lengths halve; a turned 960x1280 image
    # stretches to 480x640, also at half its size.
    upright, turned = script.Image(1280, 960, 0), script.Image(960, 1280, 1)

    assert script.ransac_threshold(truth, upright, upright) == pytest.approx(1 / 500)
    assert script.ransac_threshold(truth, upright, turned) == pytest.approx(1 / 500)


@pytest.mark.parametrize("rotation", [0, 1, 2, 3])
def test_keypoints_return_to_the_original_image_pixels(rotation: int, load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("accuracy")
    # The stretched image before its turns, each pixel holding its own (x, y), turned as the dataset turns it.
    width, height = (480, 640) if rotation % 2 else (640, 480)
    ys, xs = np.mgrid[0:height, 0:width]
    turned = np.rot90(np.stack([xs, ys], -1), k=rotation)
    assert turned.shape[:2] == (480, 640)
    points = np.asarray([[0, 0], [639, 0], [17, 400], [600, 479]])  # (x, y) in SuperPoint's turned input
    stretched = turned[points[:, 1], points[:, 0]]
    image = script.Image(width=width * 2, height=height * 3, rotation=rotation)

    np.testing.assert_allclose(script.original_pixels(points.astype(np.float64), image), stretched * [2, 3])


def test_the_mpk_takes_each_input_as_one_row_in_ev74_memory_and_scores_every_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    script = load_script("accuracy")
    _write_val(tmp_path / "yfcc100m-superpoint-open-val", 3)
    pyneat = sys.modules["pyneat"]
    monkeypatch.setattr(pyneat.Tensor, "from_numpy", lambda array, **options: (array, options))
    runner = pyneat.Model.return_value.build.return_value
    runner.run.side_effect = lambda tensors, timeout_ms: [SimpleNamespace(to_numpy=lambda copy: _diagonal())]
    reports: list[dict] = []
    monkeypatch.setattr(script.model_report, "from_accuracy", lambda datasets: (
        reports.append(datasets) or SimpleNamespace(save=lambda output: None, document={"datasets": datasets})
    ))
    dataset = f"yfcc100m-superpoint-open-val={tmp_path}"

    assert script.main(["--mpk", "model=m.tar.gz", "--dataset", dataset, "--output", "out"]) == 0

    # The runner is built once, on the first pair, and runs both pairs.
    pyneat.Model.return_value.build.assert_called_once()
    assert runner.run.call_count == 2
    tensors = runner.run.call_args.args[0]
    assert [array.shape for array, _ in tensors] == [(1, 1, 512, 128), (1, 1, 512, 256)] * 2
    assert all(options == {"copy": True, "memory": pyneat.TensorMemory.EV74} for _, options in tensors)
    ((dataset_id, result),) = reports[0].items()
    assert dataset_id == "yfcc100m-superpoint-open-val"
    assert set(result["metrics"]) == {"pose_auc_5", "pose_auc_10", "pose_auc_20"}
    assert (result["evaluated_samples"], result["details"]["mean_matches"]) == (2, 512)


def test_one_runner_scores_each_dataset_into_one_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    script = load_script("accuracy")
    # Three usable pairs in the first dataset and two in the second, so that reading one directory twice fails.
    _write_val(tmp_path / "first" / "yfcc100m-superpoint-open-val", 4)
    _write_val_with_two_usable_pairs(tmp_path / "second" / "drone-airfield-renders-superpoint-open-magicleapdemo-val")
    pyneat = sys.modules["pyneat"]
    monkeypatch.setattr(pyneat.Tensor, "from_numpy", lambda array, **options: (array, options))
    runner = pyneat.Model.return_value.build.return_value
    runner.run.side_effect = lambda tensors, timeout_ms: [SimpleNamespace(to_numpy=lambda copy: _diagonal())]
    reports: list[dict] = []
    monkeypatch.setattr(script.model_report, "from_accuracy", lambda datasets: (
        reports.append(datasets) or SimpleNamespace(save=lambda output: None, document={"datasets": datasets})
    ))
    datasets = [
        f"yfcc100m-superpoint-open-val={tmp_path / 'first'}",
        f"drone-airfield-renders-superpoint-open-magicleapdemo-val={tmp_path / 'second'}",
    ]

    arguments = ["--mpk", "model=m.tar.gz", "--output", "out"]
    assert script.main([*arguments, "--dataset", datasets[0], "--dataset", datasets[1]]) == 0

    pyneat.Model.return_value.build.assert_called_once()
    assert runner.run.call_count == 5
    (report,) = reports
    assert list(report) == ["yfcc100m-superpoint-open-val", "drone-airfield-renders-superpoint-open-magicleapdemo-val"]
    samples = [(result["evaluated_samples"], result["available_samples"]) for result in report.values()]
    assert samples == [(3, 3), (2, 2)]
    with pytest.raises(SystemExit, match="names a dataset twice"):
        script.main([*arguments, "--dataset", datasets[0], "--dataset", datasets[0]])


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_a_non_finite_assignment_fails_the_run_instead_of_giving_matches(
    value: float, tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    script = load_script("accuracy")
    root = _write_val(tmp_path / "yfcc100m-superpoint-open-val", 2)
    assignment = _diagonal()
    assignment[0, 7, 3] = value

    with pytest.raises(RuntimeError, match="NaN or infinite"):
        script.evaluate(root, script.usable_pairs(root), lambda inputs: assignment)


@pytest.mark.parametrize("scorers", [1, 2])
def test_each_pair_keeps_its_own_score_with_any_number_of_scorer_threads(
    scorers: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    script = load_script("accuracy")
    root = _write_val(tmp_path / "yfcc100m-superpoint-open-val", 8)
    # Seven pairs, more than either queue holds, each with its own number of matches.
    match_counts = [100, 400, 0, 300, 50, 512, 200]
    assignments = [_diagonal(count) for count in match_counts]
    pairs, outputs = script.usable_pairs(root), iter(assignments)
    images, truths = script.read_images(root), script.read_ground_truth(root)
    monkeypatch.setattr(script, "SCORERS", scorers)

    scored = list(script.pair_errors(root, pairs, lambda inputs: next(outputs)))

    assert [matched for _, matched in scored] == match_counts
    alone = [
        script.pair_error(images, pair, truths[pair], (script.features(root, pair.name0)[0],
                                                       script.features(root, pair.name1)[0]), assignment)
        for pair, assignment in zip(pairs, assignments)
    ]
    np.testing.assert_array_equal(scored, alone)


def test_the_matcher_runs_ahead_of_the_scorers_by_two_pairs_per_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    script = load_script("accuracy")
    root = _write_val(tmp_path / "yfcc100m-superpoint-open-val", 8)
    runs: list[int] = []
    monkeypatch.setattr(script, "SCORERS", 1)

    scored = script.pair_errors(root, script.usable_pairs(root), lambda inputs: runs.append(1) or _diagonal())
    runs_at_each_score = [len(runs) for _ in scored]

    assert runs_at_each_score == [3, 4, 5, 6, 7, 7, 7]


def test_an_assignment_keeps_its_values_while_the_next_pair_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    script = load_script("accuracy")
    root = _write_val(tmp_path / "yfcc100m-superpoint-open-val", 2)
    # A runner that returns every result in the same memory.
    memory = np.zeros((1, 512, 512), np.float32)

    def run(tensors: list, timeout_ms: int) -> list[SimpleNamespace]:
        memory[:] += 1
        return [SimpleNamespace(to_numpy=lambda copy: memory.copy() if copy else memory)]

    returned: list[np.ndarray] = []

    def evaluate(root: Path, pairs: list, assignment_of: Callable) -> tuple[dict[str, float], float]:
        inputs = {name: np.zeros(1, np.float32) for name in script.INPUT_SHAPES}
        returned.extend([assignment_of(inputs), assignment_of(inputs)])
        return {}, 0.0

    sys.modules["pyneat"].Model.return_value.build.return_value.run.side_effect = run
    monkeypatch.setattr(script, "evaluate", evaluate)
    monkeypatch.setattr(script.model_report, "from_accuracy", lambda datasets: (
        SimpleNamespace(save=lambda output: None, document={"datasets": datasets})
    ))

    script.main(["--mpk", "model=m.tar.gz", "--dataset", f"x={root.parent}", "--output", "out"])

    assert [assignment.max() for assignment in returned] == [1, 2]


def test_a_limit_scores_a_seeded_sample_of_the_usable_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    script = load_script("accuracy")
    _write_val_with_two_usable_pairs(tmp_path / "yfcc100m-superpoint-open-val")
    scored: list[list] = []
    monkeypatch.setattr(script, "evaluate", lambda root, pairs, assignment_of: scored.append(pairs) or ({}, 0.0))
    reports: list[dict] = []
    monkeypatch.setattr(script.model_report, "from_accuracy", lambda datasets: (
        reports.append(datasets) or SimpleNamespace(save=lambda output: None, document={"datasets": datasets})
    ))
    arguments = ["--mpk", "model=m.tar.gz", "--dataset", f"x={tmp_path}", "--output", "out", "--limit", "1"]

    script.main(arguments)

    # The seeded draw, not the first usable pair.
    assert scored == [[script.Pair("s/1.jpg", "s/2.jpg")]]
    assert (reports[0]["x"]["evaluated_samples"], reports[0]["x"]["available_samples"]) == (1, 2)


def test_the_fp32_baseline_scores_the_onnx_with_the_accuracy_scripts_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    baseline = load_script("fp32_baseline_accuracy")
    _write_val(tmp_path / "yfcc100m-superpoint-open-val", 3)
    feeds: list[dict[str, np.ndarray]] = []
    names = ["encoding0", "descriptors0", "encoding1", "descriptors1"]

    class Session:
        def __init__(self, path: str, providers: list[str]) -> None:
            assert providers == ["CPUExecutionProvider"]

        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name=name) for name in names]

        def run(self, outputs: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            feeds.append(inputs)
            return [_diagonal().reshape(1, 512, 1, 512)]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=Session))
    output = tmp_path / "fp32-baseline.json"
    dataset = f"yfcc100m-superpoint-open-val={tmp_path}"
    arguments = ["--onnx", "model.onnx", "--dataset", dataset, "--output", str(output)]

    assert baseline.main(arguments) == 0

    result = json.loads(output.read_text(encoding="utf-8"))
    assert (result["dataset"], result["pairs"], result["mean_matches"]) == ("yfcc100m-superpoint-open-val", 2, 512)
    assert set(result["metrics"]) == {"pose_auc_5", "pose_auc_10", "pose_auc_20"}
    # The ONNX gets the matcher's inputs channels-first, not channels-last as the MPK does.
    assert [{name: value.shape for name, value in inputs.items()} for inputs in feeds] == [
        {"encoding0": (1, 128, 1, 512), "descriptors0": (1, 256, 1, 512), "encoding1": (1, 128, 1, 512),
         "descriptors1": (1, 256, 1, 512)}] * 2
    names.reverse()
    with pytest.raises(SystemExit, match="expected"):
        baseline.main(arguments)


def test_the_fp32_baseline_scores_the_limit_sample_the_board_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    baseline = load_script("fp32_baseline_accuracy")
    _write_val_with_two_usable_pairs(tmp_path / "yfcc100m-superpoint-open-val")
    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name=name) for name in baseline.INPUT_SHAPES])
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=lambda path, providers: session))
    scored: list[list] = []

    def evaluate(root: Path, pairs: list, assignment_of: Callable) -> tuple[dict[str, float], float]:
        scored.append(pairs)
        return {}, 0.0

    monkeypatch.setattr(baseline.accuracy, "evaluate", evaluate)
    output = tmp_path / "fp32-baseline.json"

    baseline.main(["--onnx", "model.onnx", "--dataset", f"x={tmp_path}", "--output", str(output), "--limit", "1"])

    # The pair accuracy.py scores with --limit 1.
    assert scored == [[baseline.accuracy.Pair("s/1.jpg", "s/2.jpg")]]


def test_the_fp32_baseline_reads_the_onnxs_assignment_with_image_0_keypoints_as_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    baseline = load_script("fp32_baseline_accuracy")
    _write_val(tmp_path / "yfcc100m-superpoint-open-val", 2)
    assignment = np.arange(512 * 512, dtype=np.float32).reshape(512, 512)

    class Session:
        def __init__(self, path: str, providers: list[str]) -> None:
            pass

        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name=name) for name in baseline.INPUT_SHAPES]

        def run(self, outputs: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            # The ONNX writes entry (i, j) at [0, j, 0, i].
            return [assignment.T[None, :, None]]

    returned: list[np.ndarray] = []

    def evaluate(root: Path, pairs: list, assignment_of: Callable) -> tuple[dict[str, float], float]:
        returned.append(assignment_of({name: np.zeros(shape, np.float32)
                                       for name, shape in baseline.INPUT_SHAPES.items()}))
        return {}, 0.0

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=Session))
    monkeypatch.setattr(baseline.accuracy, "evaluate", evaluate)
    output = tmp_path / "fp32-baseline.json"

    baseline.main(["--onnx", "model.onnx", "--dataset", f"x={tmp_path}", "--output", str(output)])

    np.testing.assert_array_equal(returned, [assignment])


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
