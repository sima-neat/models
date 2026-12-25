from __future__ import annotations

import json
import sys
from collections import deque
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


@pytest.fixture
def scorer(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("accuracy")


@pytest.fixture
def pyneat(monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]) -> MagicMock:
    module = MagicMock()
    monkeypatch.setitem(sys.modules, "pyneat", module)
    return module


@pytest.fixture
def model_package_dir(tmp_path: Path) -> Path:
    package = tmp_path / "netvlad_w8a8_mixed"
    package.mkdir()
    (package / "netvlad_w8a8_mixed_mpk.tar.gz").touch()
    (package / "licenses").mkdir()
    return package


def test_listing_splits_database_and_queries_in_official_order(tmp_path: Path, scorer: ModuleType) -> None:
    listing = tmp_path / "pitts30k_test.tsv"
    listing.write_text(
        "database\t000/a.jpg\t10.0\t20.0\ndatabase\t001/b.jpg\t30.0\t40.0\nquery\tqueries_real/000/q.jpg\t11.0\t21.0\n"
    )

    # The runners look through the archive's one top-level directory, so the listing sits directly under --dataset.
    listing = scorer.read_listing(tmp_path)

    assert (listing.database, listing.queries) == (["000/a.jpg", "001/b.jpg"], ["queries_real/000/q.jpg"])
    np.testing.assert_array_equal(listing.database_utm, [[10.0, 20.0], [30.0, 40.0]])
    np.testing.assert_array_equal(listing.query_utm, [[11.0, 21.0]])


def test_positives_include_database_images_exactly_25_m_away(scorer: ModuleType) -> None:
    database = np.array([[0.0, 0.0], [25.0, 0.0], [15.0, 20.0], [25.01, 0.0]])

    (matches,) = scorer.positives(database, np.array([[0.0, 0.0]]))

    # 25 m along an axis, and a 15-20-25 triangle, are inside the radius; 25.01 m is not.
    assert matches.tolist() == [0, 1, 2]


def test_nearest_ranks_by_l2_distance_nearest_first(scorer: ModuleType) -> None:
    database = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8], [-1.0, 0.0]], dtype=np.float32)
    queries = np.array([[0.8, 0.6], [0.0, -1.0]], dtype=np.float32)

    ranked = scorer.nearest(database, queries, 3)

    # Squared distances from (0.8, 0.6): 0.08 to (0.6, 0.8), 0.4 to (1, 0), 0.8 to (0, 1).
    assert ranked[0].tolist() == [2, 0, 1]
    # From (0, -1): (1, 0) and (-1, 0) tie at 2, ahead of (0.6, 0.8) at 3.6.
    assert sorted(ranked[1, :2].tolist()) == [0, 3] and ranked[1, 2] == 2


def test_recall_counts_a_query_once_from_its_first_true_match(scorer: ModuleType) -> None:
    predictions = np.tile(np.arange(100), (4, 1))
    truth = [np.array([0]), np.array([3, 70]), np.array([7]), np.array([200])]

    recalls = scorer.recall_at(predictions, truth)

    # Matches first appear at ranks 1, 4 and 8; the fourth query has none in its top 100.
    assert recalls == {1: 0.25, 5: 0.5, 10: 0.75, 20: 0.75, 50: 0.75, 100: 0.75}


def test_accuracy_scores_database_and_query_descriptors(
    load_script: Callable[[str], ModuleType], pyneat: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pil_image = pytest.importorskip("PIL.Image")
    accuracy = load_script("accuracy")
    monkeypatch.setattr(accuracy, "RECALL_AT", (1, 2))
    monkeypatch.setattr(accuracy, "PUBLISHED", (1,))

    image_root = tmp_path / "images"
    (image_root / "000").mkdir(parents=True)
    (image_root / "queries").mkdir(parents=True)

    # Wider than 1280, so the run needs the frame capacity accuracy.py raises.
    pil_image.fromarray(np.full((40, 1400, 3), 10, dtype=np.uint8)).save(image_root / "000/a.jpg")
    pil_image.fromarray(np.full((40, 60, 3), 20, dtype=np.uint8)).save(image_root / "000/b.jpg")
    pil_image.fromarray(np.full((40, 60, 3), 30, dtype=np.uint8)).save(image_root / "queries/q.jpg")
    (tmp_path / "pitts30k_test.tsv").write_text(
        "database\t000/a.jpg\t0.0\t0.0\ndatabase\t000/b.jpg\t100.0\t0.0\nquery\tqueries/q.jpg\t5.0\t0.0\n",
        encoding="utf-8",
    )

    desc_a = np.zeros((1, 4096), dtype=np.float32)
    desc_a[0, 0] = 1.0
    desc_b = np.zeros((1, 4096), dtype=np.float32)
    desc_b[0, 1] = 1.0
    desc_q = np.zeros((1, 4096), dtype=np.float32)
    desc_q[0, 0] = 1.0

    outputs = []
    for vec in (desc_a, desc_b, desc_q):
        tensor = MagicMock()
        tensor.to_numpy.return_value = vec
        outputs.append([tensor])

    pyneat.__version__ = "test"
    runner = pyneat.Model.return_value.build.return_value
    runner.push.return_value = True
    runner.pull.side_effect = [SimpleNamespace(tensors=tensors) for tensors in outputs]

    mpk = tmp_path / "netvlad_w8a8_mixed_mpk.tar.gz"
    mpk.touch()
    output = tmp_path / "report"
    args = ["--mpk", f"model={mpk}", "--dataset", f"pitts30k-val={tmp_path}", "--output", str(output)]

    assert accuracy.main(args) == 0

    report = json.loads((output / "model-report.json").read_text(encoding="utf-8"))
    dataset_report = report["datasets"]["pitts30k-val"]
    assert dataset_report["metrics"] == {"recall_at_1": 1.0}
    assert (dataset_report["evaluated_samples"], dataset_report["available_samples"]) == (1, 1)
    assert dataset_report["details"]["database_images"] == 2


def descriptor_for(frame: np.ndarray) -> SimpleNamespace:
    """The double's descriptor for a frame: ones at its first pixel's value and at its width."""
    vector = np.zeros((1, 4096), np.float32)
    vector[0, [int(frame[0, 0, 0]), 1000 + frame.shape[1]]] = 1.0
    return SimpleNamespace(to_numpy=lambda copy: vector.copy())


class FakeRunner:
    """Replaces only the device runner: push queues a frame, pull returns its descriptor in push order."""

    def __init__(self) -> None:
        self.queued: deque[np.ndarray] = deque()

    def push(self, tensors: list[np.ndarray]) -> bool:
        self.queued.append(tensors[0])
        return True

    def pull(self, timeout_ms: int) -> SimpleNamespace | None:
        return SimpleNamespace(tensors=[descriptor_for(self.queued.popleft())]) if self.queued else None

    def run(self, tensors: list[np.ndarray], timeout_ms: int) -> list[SimpleNamespace]:
        return [descriptor_for(tensors[0])]

    def close_input(self) -> None:
        pass

    def close(self) -> None:
        pass


@pytest.fixture
def runner(pyneat: MagicMock) -> FakeRunner:
    """Feed the runner the frame itself, as a copy, so its descriptors depend on each input."""
    device = FakeRunner()
    pyneat.Tensor.from_numpy.side_effect = lambda array, **_: array.copy()
    pyneat.Model.return_value.build.return_value = device
    return device


@pytest.fixture
def pitts_images(tmp_path: Path) -> Callable[..., list[str]]:
    """Write one PNG per (height, width, first channel) under images/ and return their names."""
    pil_image = pytest.importorskip("PIL.Image")
    (tmp_path / "images").mkdir()

    def write(*shapes: tuple[int, int, int]) -> list[str]:
        names = []
        for index, (height, width, value) in enumerate(shapes):
            name = f"{index:03d}.png"
            pil_image.fromarray(np.full((height, width, 3), [value, 2, 1], np.uint8)).save(tmp_path / "images" / name)
            names.append(name)
        return names

    return write


def test_queued_descriptors_match_synchronous_infer(load_script, runner, model_package_dir, pitts_images, tmp_path):
    accuracy = load_script("accuracy")
    # Mixed geometry and one image past the queue depth.
    names = pitts_images((32, 48, 1), (40, 24, 9), (20, 30, 7), (64, 16, 2), (33, 47, 5))

    with load_script("inference").Netvlad(model_package_dir) as model:
        descriptors = accuracy.describe(model, tmp_path, names, "database")
        expected = []
        for name in names:
            with accuracy.Image.open(tmp_path / "images" / name) as source:
                expected.append(model.infer(np.asarray(source.convert("RGB"))))

    np.testing.assert_array_equal(descriptors, np.stack(expected), strict=True)
    assert [np.flatnonzero(row).tolist() for row in descriptors[:2]] == [[1, 1048], [9, 1024]]


def test_infer_preprocesses_in_neat_and_returns_owned_descriptors(
    load_script: Callable[[str], ModuleType], pyneat: MagicMock, model_package_dir: Path
) -> None:
    inference = load_script("inference")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    payload = np.full((1, 4096), 0.25, dtype=np.float32)
    output = MagicMock()
    output.to_numpy.side_effect = lambda *, copy: payload.copy() if copy else payload
    pyneat.Model.return_value.build.return_value.run.return_value = [output]

    with inference.Netvlad(model_package_dir) as extractor:
        first = extractor.infer(frame)
        payload.fill(0.5)  # The runner writes its next result into the same buffer.
        second = extractor.infer(frame)

    # Neat stretches the frame to the model input and applies ImageNet normalization.
    options = pyneat.ModelOptions.return_value
    assert options.preprocess.kind == pyneat.InputKind.Image
    assert options.preprocess.resize.mode == pyneat.ResizeMode.Stretch
    assert options.preprocess.resize.enable == pyneat.AutoFlag.On
    assert options.preprocess.preset == pyneat.NormalizePreset.ImageNet
    np.testing.assert_array_equal(first, np.full(4096, 0.25, dtype=np.float32))
    np.testing.assert_array_equal(second, np.full(4096, 0.5, dtype=np.float32))


def test_inference_cli_prints_the_descriptor_of_a_wide_image(
    load_script: Callable[[str], ModuleType],
    pyneat: MagicMock,
    model_package_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    inference = load_script("inference")
    # Wider than a 720p frame, so the CLI sizes the model for this image.
    image = tmp_path / "frame.jpg"
    assert cv2.imwrite(str(image), np.full((800, 1400, 3), 90, np.uint8))
    vector = np.zeros((1, 4096), dtype=np.float32)
    vector[0, 0] = 1.0
    output = MagicMock()
    output.to_numpy.return_value = vector
    pyneat.Model.return_value.build.return_value.run.return_value = [output]

    assert inference.main(["--model-package-dir", str(model_package_dir), "--input", str(image)]) == 0

    options = pyneat.ModelOptions.return_value
    assert (options.preprocess.input_max_width, options.preprocess.input_max_height) == (1400, 800)
    assert capsys.readouterr().out == "descriptor=(4096,) norm=1.000\n"


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["pitts30k-val"]["evaluated_samples"] == 6816
