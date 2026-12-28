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
import yaml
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

    ((pair, truth),) = script.read_ground_truth(root).items()
    assert (pair.name0, pair.name1) == ("s/0.jpg", "s/1.jpg")
    np.testing.assert_array_equal(truth.intrinsics0, np.eye(3))
    np.testing.assert_array_equal(truth.pose, [[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    assert script.read_images(root)["s/0.jpg"] == script.Image(1280, 960, 0)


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


def _assignment(encoding0: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """A diagonal assignment whose match count follows the pair's first input, so that one pair scored with another
    pair's output changes the result."""
    return [_diagonal(int(np.abs(encoding0).sum() * 7) % 512)]


def _pyneat(pyneat_runners: Callable, predict: Callable[..., list[np.ndarray]]) -> list:
    """The shared PyNeat stand-in, accepting the memory option inference.py names for each input."""
    runners = pyneat_runners(predict)
    return runners


def test_queued_pairs_match_the_synchronous_path_in_pair_order(
    tmp_path: Path, pyneat_runners: Callable, load_script: Callable[[str], ModuleType], matcher_dir: Path
) -> None:
    _pyneat(pyneat_runners, _assignment)
    script, inference = load_script("accuracy"), load_script("inference")
    root = _write_val(tmp_path / "yfcc100m-superpoint-open-val", 8)
    pairs = script.usable_pairs(root)

    with inference.LightglueSima(matcher_dir) as matcher:

        def match_indices(image_a, image_b):
            features_a, features_b = (inference.Features(*image, image_size=(640, 480)) for image in (image_a, image_b))
            return matcher.infer(features_a, features_b).indices

        expected = list(script.matched_pairs(root, pairs, match_indices))
        options = SimpleNamespace(queue_depth=script.QUEUE_DEPTH)
        with script.RunnerQueue(matcher.model, options) as queue:
            queued_pairs = list(script.predict(matcher, root, pairs, queue))

    # Every pair gets its own match count, so an output paired with the wrong pair would show.
    assert len({len(indices) for _, _, indices in expected}) == len(pairs) == 7
    assert [pair for pair, _, _ in queued_pairs] == pairs
    for (_, keypoints, indices), (_, expected_keypoints, expected_indices) in zip(queued_pairs, expected, strict=True):
        np.testing.assert_array_equal(indices, expected_indices)
        np.testing.assert_array_equal(keypoints, expected_keypoints)


def test_main_scores_a_seeded_sample_of_the_usable_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pyneat_runners: Callable, load_script: Callable[[str], ModuleType]
) -> None:
    monkeypatch.setitem(sys.modules, "models.superpoint_open.scripts.inference", None)
    runners = _pyneat(pyneat_runners, lambda *inputs: [_diagonal()])
    script, calibration = load_script("accuracy"), load_script("calibration")
    root = _write_val_with_two_usable_pairs(tmp_path / "yfcc100m-superpoint-open-val")
    mpk = tmp_path / "m.tar.gz"
    mpk.touch()
    dataset = f"yfcc100m-superpoint-open-val={tmp_path}"
    output = tmp_path / "out"

    assert script.main(["--mpk", f"model={mpk}", "--dataset", dataset, "--output", str(output), "--limit", "1"]) == 0

    # The seeded draw, not the first usable pair, reaches the matcher as calibration prepares it.
    expected = calibration.matcher_inputs(script.features(root, "s/1.jpg"), script.features(root, "s/2.jpg"))
    (inputs,) = runners[0].inputs
    for array, value in zip(inputs, expected.values(), strict=True):
        np.testing.assert_array_equal(array, value)
    report = json.loads((output / "model-report.json").read_text(encoding="utf-8"))
    result = report["datasets"]["yfcc100m-superpoint-open-val"]
    assert set(result["metrics"]) == {"pose_auc_5", "pose_auc_10", "pose_auc_20"}
    assert (result["evaluated_samples"], result["available_samples"]) == (1, 2)
    assert result["details"]["mean_matches"] == 512


def test_main_scores_each_dataset_into_one_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(sys.modules, "models.superpoint_open.scripts.inference", None)
    runners = _pyneat(pyneat_runners, lambda *inputs: [_diagonal()])
    script = load_script("accuracy")
    # Three usable pairs in the first dataset and two in the second, so that reading one directory twice fails.
    _write_val(tmp_path / "first" / "yfcc100m-superpoint-open-val", 4)
    _write_val_with_two_usable_pairs(tmp_path / "second" / "drone-airfield-renders-superpoint-open-magicleapdemo-val")
    mpk = tmp_path / "m.tar.gz"
    mpk.touch()
    output = tmp_path / "out"
    datasets = [
        f"yfcc100m-superpoint-open-val={tmp_path / 'first'}",
        f"drone-airfield-renders-superpoint-open-magicleapdemo-val={tmp_path / 'second'}",
    ]
    arguments = ["--mpk", f"model={mpk}", "--output", str(output)]

    assert script.main([*arguments, "--dataset", datasets[0], "--dataset", datasets[1]]) == 0

    assert sum(len(runner.inputs) for runner in runners) == 5
    report = json.loads((output / "model-report.json").read_text(encoding="utf-8"))
    assert list(report["datasets"]) == [
        "yfcc100m-superpoint-open-val",
        "drone-airfield-renders-superpoint-open-magicleapdemo-val",
    ]
    samples = [(result["evaluated_samples"], result["available_samples"]) for result in report["datasets"].values()]
    assert samples == [(3, 3), (2, 2)]
    with pytest.raises(SystemExit) as stopped:
        script.main([*arguments, "--dataset", datasets[0], "--dataset", datasets[0]])
    assert stopped.value.code == 2
    assert "names a dataset twice" in capsys.readouterr().err


def test_score_fails_when_fewer_pairs_were_matched_than_sampled(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    script = load_script("accuracy")
    root = _write_val(tmp_path / "yfcc100m-superpoint-open-val", 3)
    pairs = script.usable_pairs(root)
    matched = script.matched_pairs(root, pairs[:1], lambda a, b: np.empty((0, 2), int))

    with pytest.raises(RuntimeError, match="scored 1 of 2 pairs"):
        script.score(root, pairs, matched)


@pytest.mark.parametrize("scorers", [1, 2])
def test_each_pair_keeps_its_own_score_with_any_number_of_scorer_threads(
    scorers: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    script = load_script("accuracy")
    root = _write_val(tmp_path / "yfcc100m-superpoint-open-val", 8)
    # Seven pairs, more than either queue holds, each with its own number of matches.
    match_counts = [100, 400, 0, 300, 50, 512, 200]
    indices = [np.column_stack([np.arange(count)] * 2) for count in match_counts]
    pairs, outputs = script.usable_pairs(root), iter(indices)
    images, truths = script.read_images(root), script.read_ground_truth(root)
    monkeypatch.setattr(script, "SCORERS", scorers)

    scored = list(script.pair_errors(root, script.matched_pairs(root, pairs, lambda a, b: next(outputs))))

    assert [matched for _, matched in scored] == match_counts
    alone = [
        script.pair_error(
            images,
            pair,
            truths[pair],
            (script.features(root, pair.name0)[0], script.features(root, pair.name1)[0]),
            matched,
        )
        for pair, matched in zip(pairs, indices)
    ]
    np.testing.assert_array_equal(scored, alone)


def _converted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, baseline: ModuleType, session: Any) -> Path:
    """A converted directory whose model.onnx opens as session."""
    converted = tmp_path / "converted"
    converted.mkdir()
    (converted / "model.onnx").touch()
    session.get_providers = lambda: ["CPUExecutionProvider"]
    monkeypatch.setattr(baseline.onnx_baseline, "open_session", lambda graph: session)
    return converted


def test_the_baseline_scores_the_onnx_with_the_accuracy_scripts_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    baseline = load_script("baseline_accuracy")
    _write_val(tmp_path / "first" / "yfcc100m-superpoint-open-val", 4)
    _write_val_with_two_usable_pairs(tmp_path / "second" / "drone-airfield-renders-superpoint-open-magicleapdemo-val")
    feeds: list[dict[str, np.ndarray]] = []
    names = ["encoding0", "descriptors0", "encoding1", "descriptors1"]

    class Session:
        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name=name) for name in names]

        def run(self, outputs: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            feeds.append(inputs)
            return [_diagonal().reshape(1, 512, 1, 512)]

    converted = _converted(tmp_path, monkeypatch, baseline, Session())
    output = tmp_path / "results"
    datasets = [
        f"yfcc100m-superpoint-open-val={tmp_path / 'first'}",
        f"drone-airfield-renders-superpoint-open-magicleapdemo-val={tmp_path / 'second'}",
    ]
    arguments = [
        "--model-dir",
        str(converted),
        "--dataset",
        datasets[0],
        "--dataset",
        datasets[1],
        "--output",
        str(output),
    ]

    assert baseline.main(arguments) == 0

    result = json.loads((output / "reference.json").read_text(encoding="utf-8"))
    assert list(result["datasets"]) == [
        "yfcc100m-superpoint-open-val",
        "drone-airfield-renders-superpoint-open-magicleapdemo-val",
    ]
    assert [(entry["evaluated_samples"], entry["available_samples"]) for entry in result["datasets"].values()] == [
        (3, 3),
        (2, 2),
    ]
    assert len(result["reference_metrics"]) == 2
    for reference, dataset_id in zip(
        result["reference_metrics"],
        ("yfcc100m-superpoint-open", "drone-airfield-renders-superpoint-open-magicleapdemo"),
        strict=True,
    ):
        assert reference["dataset"] == {"id": dataset_id, "split": "val"}
        assert set(reference["metrics"]) == {"pose_auc_5", "pose_auc_10", "pose_auc_20"}
        assert "512.0 per pair" in reference["conditions"]
    # The ONNX gets the matcher's inputs channels-first, not channels-last as the MPK does.
    assert [{name: value.shape for name, value in inputs.items()} for inputs in feeds] == [
        {
            "encoding0": (1, 128, 1, 512),
            "descriptors0": (1, 256, 1, 512),
            "encoding1": (1, 128, 1, 512),
            "descriptors1": (1, 256, 1, 512),
        }
    ] * 5


def test_the_baseline_reads_the_onnxs_assignment_with_image_0_keypoints_as_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    baseline = load_script("baseline_accuracy")
    _write_val(tmp_path / "yfcc100m-superpoint-open-val", 2)
    assignment = np.zeros((512, 512), np.float32)
    assignment[2, 15] = 0.9

    class Session:
        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name=name) for name in baseline.calibration.INPUT_SHAPES]

        def run(self, outputs: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            # The ONNX writes entry (i, j) at [0, j, 0, i].
            return [assignment.T[None, :, None]]

    returned: list[np.ndarray] = []

    def evaluate(root: Path, pairs: list, match_indices: Callable) -> tuple[dict[str, float], float]:
        first, second = pairs[0].name0, pairs[0].name1
        image_a = baseline.accuracy.features(root, first)
        image_b = baseline.accuracy.features(root, second)
        returned.append(match_indices(image_a, image_b))
        return {}, 0.0

    converted = _converted(tmp_path, monkeypatch, baseline, Session())
    monkeypatch.setattr(baseline.accuracy, "evaluate", evaluate)
    dataset = f"yfcc100m-superpoint-open-val={tmp_path}"
    arguments = ["--model-dir", str(converted), "--dataset", dataset, "--output", str(tmp_path)]

    baseline.main([*arguments, "--validate-only"])

    np.testing.assert_array_equal(returned, [[[2, 15]]])


def _baseline_arguments(tmp_path: Path, *datasets: str) -> list[str]:
    """Command-line arguments of a baseline run on a converted directory and two one-pair datasets."""
    (tmp_path / "converted").mkdir(exist_ok=True)
    for name in ("yfcc", "airfield"):
        if not (tmp_path / name).exists():
            _write_val(tmp_path / name / f"{name}-val", 2)
    entries = {
        "yfcc": f"yfcc100m-superpoint-open-val={tmp_path / 'yfcc'}",
        "airfield": f"drone-airfield-renders-superpoint-open-magicleapdemo-val={tmp_path / 'airfield'}",
    }
    flags = [flag for dataset in datasets for flag in ("--dataset", entries.get(dataset, dataset))]
    return ["--model-dir", str(tmp_path / "converted"), *flags, "--output", str(tmp_path / "results")]


@pytest.mark.parametrize(
    ("datasets", "message"),
    [
        (["yfcc100m-superpoint-open-val"], "--dataset must be NAME=DIRECTORY"),
        (["=directory"], "--dataset must be NAME=DIRECTORY"),
        (["yfcc", "yfcc100m-keypoints-val=directory"], "unknown dataset 'yfcc100m-keypoints-val'"),
        (["yfcc", "airfield", "yfcc"], "--dataset names 'yfcc100m-superpoint-open-val' twice"),
        (["yfcc100m-superpoint-open-val=no-such-directory"], "missing dataset directory: no-such-directory"),
    ],
)
def test_the_baseline_rejects_datasets_it_cannot_score(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
    capsys: pytest.CaptureFixture[str],
    datasets: list[str],
    message: str,
) -> None:
    baseline = load_script("baseline_accuracy")

    with pytest.raises(SystemExit) as stopped:
        baseline.main(_baseline_arguments(tmp_path, *datasets))

    assert stopped.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("existing", ["reference.json", "reference-metrics.yaml"])
def test_the_baseline_never_overwrites_earlier_results(
    tmp_path: Path, load_script: Callable[[str], ModuleType], capsys: pytest.CaptureFixture[str], existing: str
) -> None:
    baseline = load_script("baseline_accuracy")
    arguments = _baseline_arguments(tmp_path, "yfcc")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / existing).write_text("earlier", encoding="utf-8")

    with pytest.raises(SystemExit) as stopped:
        baseline.main(arguments)

    assert stopped.value.code == 2
    assert f"output directory already has {existing}" in capsys.readouterr().err
    assert (tmp_path / "results" / existing).read_text(encoding="utf-8") == "earlier"


def test_the_baselines_validate_only_runs_one_pair_per_dataset_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    baseline = load_script("baseline_accuracy")
    _write_val(tmp_path / "yfcc" / "yfcc-val", 4)
    arguments = _baseline_arguments(tmp_path, "yfcc", "airfield")
    runs = []

    class Session:
        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name=name) for name in baseline.calibration.INPUT_SHAPES]

        def run(self, outputs: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            runs.append(inputs)
            return [_diagonal().reshape(1, 512, 1, 512)]

    monkeypatch.setattr(baseline.onnx_baseline, "open_session", lambda graph: Session())

    assert baseline.main([*arguments, "--validate-only"]) == 0

    assert len(runs) == 2
    assert not (tmp_path / "results").exists()


def test_the_baselines_conditions_name_the_decode_of_every_declared_dataset(
    load_script: Callable[[str], ModuleType], model_dir: Path
) -> None:
    declared = yaml.safe_load((model_dir / "model.yaml").read_text(encoding="utf-8"))

    decodes = load_script("baseline_accuracy").DECODES

    assert set(decodes) == {dataset["id"] for dataset in declared["accuracy"]["datasets"]}
    for reference in declared["reference_metrics"]:
        conditions = " ".join(reference["conditions"].split())
        assert decodes[reference["dataset"]["id"]] in conditions


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["yfcc100m-superpoint-open-val"]["evaluated_samples"] == 4000
    assert accuracy["datasets"]["drone-airfield-renders-superpoint-open-magicleapdemo-val"]["evaluated_samples"] == 3545


@pytest.fixture
def matcher_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "matcher"
    folder.mkdir()
    (folder / "lightglue_sima_w8a8_mixed_mpk.tar.gz").touch()
    return folder


def test_cli_prints_the_mutual_matches_of_the_paired_extractors_keypoints(
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    matcher_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    # Reload the actual paired extractor with this test's PyNeat module and restore the old import on exit.
    module = "models.superpoint_open.scripts.inference"
    monkeypatch.setitem(sys.modules, module, None)
    monkeypatch.delitem(sys.modules, module)
    script, calibration = load_script("inference"), load_script("calibration")
    pyneat = script.pyneat
    extractor_dir = tmp_path / "extractor"
    extractor_dir.mkdir()
    (extractor_dir / "superpoint_open_w8a8_mpk.tar.gz").touch()
    images = [tmp_path / "a.png", tmp_path / "b.png"]
    # A landscape and a portrait image, so neither one's size covers both.
    for path, value, size in zip(images, (20, 70), ((800, 1600), (1500, 700)), strict=True):
        assert cv2.imwrite(str(path), np.full((*size, 3), value, np.uint8))
    # SuperPoint finds 512 keypoints at (20, 20) in image A and at (70, 70) in image B.
    results = []
    for value in (20, 70):
        decoded = MagicMock()
        decoded.keypoints.to_numpy.return_value = np.full((512, 2), value, np.float32)
        decoded.scores.to_numpy.return_value = np.ones(512, np.float32)
        decoded.descriptors.to_numpy.return_value = np.full((512, 256), 1 / 16, np.float32)
        results.append([decoded])
    pyneat.decode_superpoint.side_effect = results
    pyneat.Tensor.from_numpy.side_effect = lambda array, **options: array
    assignment = np.zeros((512, 512), np.float32)
    assignment[2, 511] = 0.8
    assignment[5, 511] = 0.5  # Only the stronger pair is mutual.
    assignment[6, 8] = 0.1  # Exactly the threshold.
    assignment[511, 12] = 0.4
    extractor, matcher = MagicMock(), MagicMock()
    matcher.build.return_value.run.return_value = [SimpleNamespace(to_numpy=lambda copy: assignment.copy())]
    pyneat.Model.side_effect = lambda path, options: extractor if Path(path).parent == extractor_dir else matcher

    args = ["--model-package-dir", str(extractor_dir), str(matcher_dir), "--input", *map(str, images)]
    assert script.main(args) == 0

    # Two mutual matches above the threshold: (2, 511) and (511, 12).
    assert capsys.readouterr().out == "matches=2\n"
    options = pyneat.Model.call_args_list[0].args[1]
    # The decode the weights were tuned for, at a threshold that leaves 512 keypoints.
    assert (options.top_k, options.superpoint.profile) == (512, pyneat.SuperPointProfile.MagicLeapDemoV1)
    assert options.score_threshold == 0.0005
    assert (options.preprocess.input_max_width, options.preprocess.input_max_height) == (1600, 1500)
    first, second = extractor.build.return_value.run.call_args_list
    assert first.args[0][0].mean() < second.args[0][0].mean()
    encoding_a, _, encoding_b, _ = matcher.build.return_value.run.call_args.args[0]
    for value, encoding in ((20, encoding_a), (70, encoding_b)):
        points = np.full((512, 2), value, np.float32)
        np.testing.assert_array_equal(encoding[0, 0], calibration.encoding(calibration.normalized(points)))
