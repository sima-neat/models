from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def _mvtec(root: Path, categories: dict[str, tuple[int, int, int]]) -> Path:
    """An MVTec AD layout: per category, train/good, test/good and test/crack images, each file one byte: its
    index, odd for a defect."""
    for category, (train, good, crack) in categories.items():
        for folder, count, defect in (("train/good", train, 0), ("test/good", good, 0), ("test/crack", crack, 1)):
            directory = root / category / folder
            directory.mkdir(parents=True)
            for index in range(count):
                (directory / f"{index:03}.png").write_bytes(bytes([2 * index + defect]))
    return root


def test_mpk_argument_names_exactly_the_model_component(load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("accuracy")

    mpk = script.parse_mpks(["model=/data/model_mpk.tar.gz"])

    assert mpk == Path("/data/model_mpk.tar.gz")
    with pytest.raises(SystemExit, match="exactly model=<path>"):
        script.parse_mpks(["backbone=/data/model_mpk.tar.gz"])


def test_prefetched_images_keep_their_order(load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("accuracy")
    items = list(range(script.PREFETCH * 3 + 1))

    loaded = list(script.prefetched(lambda item: item * 2, items))

    assert loaded == [item * 2 for item in items]


@pytest.mark.parametrize(
    ("scores", "labels", "expected"),
    [
        ([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], 1.0),
        ([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1], 0.0),
        # One defect below one good image: 3 of 4 pairs ranked right.
        ([0.1, 0.5, 0.4, 0.9], [0, 0, 1, 1], 0.75),
        # A tie between a good and a defective image counts half.
        ([0.1, 0.5, 0.5, 0.9], [0, 0, 1, 1], 0.875),
    ],
)
def test_auroc_counts_the_pairs_ranked_right(
    load_script: Callable[[str], ModuleType], scores: list[float], labels: list[int], expected: float
) -> None:
    script = load_script("accuracy")

    result = script.auroc(np.asarray(scores), np.asarray(labels))

    assert result == pytest.approx(expected)


def test_coreset_keeps_the_ratio_and_picks_the_farthest_rows(load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("accuracy")
    # 99 rows near the origin and one far away: the second pick, after the seeded first row, is the far one.
    rows = np.random.default_rng(0).normal(scale=0.01, size=(100, 16)).astype(np.float16)
    rows[57] = 100

    selected = script.coreset(rows, 0.02, 0)

    assert list(selected) == [0, 57]
    assert len(script.coreset(rows, 0.1, 0)) == 10
    assert len(set(script.coreset(rows, 0.1, 0))) == 10


def test_image_score_follows_the_papers_equation_7(load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("accuracy")
    bank = np.asarray([[0, 0], [1, 0], [0, 1], [5, 5]], dtype=np.float32)
    norms = np.einsum("ij,ij->i", bank, bank)
    # The second patch is 3 from its match, [0, 0]; that match's 3 nearest bank rows are itself, [1, 0] and [0, 1].
    patches = np.asarray([[0.9, 0.1], [-3, 0]], dtype=np.float32)
    support = np.asarray([3.0, 4.0, np.sqrt(10)])
    weight = 1 - np.exp(support[0]) / np.exp(support).sum()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(script, "NEIGHBOURS", 3)
        score = script.image_score(patches, bank, norms)

    assert score == pytest.approx(weight * 3, rel=1e-5)


@pytest.mark.parametrize("layout", ["channels_last", "channels_first"])
def test_decode_reads_either_layout_of_the_patch_features(
    load_script: Callable[[str], ModuleType], layout: str
) -> None:
    script = load_script("accuracy")
    features = np.arange(28 * 28 * 1536, dtype=np.float32).reshape(1, 28, 28, 1536)
    output = features if layout == "channels_last" else features.transpose(0, 3, 1, 2)

    rows = script.decode(output)

    np.testing.assert_array_equal(rows, features.reshape(784, 1536))


@pytest.mark.parametrize(
    ("output", "message"), [(np.zeros((1, 14, 14, 1536)), "28x28"), (np.full((1, 28, 28, 1536), np.nan), "non-finite")]
)
def test_decode_rejects_another_shape_and_non_finite_values(
    load_script: Callable[[str], ModuleType], output: np.ndarray, message: str
) -> None:
    script = load_script("accuracy")

    with pytest.raises(ValueError, match=message):
        script.decode(output.astype(np.float32))


def test_categories_need_train_images_and_both_kinds_of_test_image(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    script = load_script("accuracy")
    dataset = _mvtec(tmp_path, {"bottle": (2, 1, 1), "cable": (2, 1, 0)})
    (tmp_path / "license.txt").write_text("CC BY-NC-SA 4.0")

    found = script.categories(dataset)

    assert found == ["bottle", "cable"]
    train, test, labels = script.category_images(dataset, "bottle")
    assert ([path.parent.name for path in test], list(labels), len(train)) == (["crack", "good"], [1, 0], 2)
    with pytest.raises(ValueError, match="cable needs"):
        script.category_images(dataset, "cable")


def test_evaluation_scores_a_seeded_sample_of_whole_categories(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("accuracy")
    dataset = _mvtec(tmp_path, {name: (3, 2, 2) for name in ("bottle", "cable", "grid", "screw")})
    monkeypatch.setattr(script, "CORESET_RATIO", 0.5)
    # A good image's patches all match the train patches, and a defect's are moved off them.
    monkeypatch.setattr(script, "preprocess_image", lambda content: content[0] % 2)

    def extract(defect: int) -> np.ndarray:
        return np.full((script.PATCHES, script.FEATURES), 3.0 * defect, dtype=np.float32)

    result = script.evaluate(dataset, extract, 2)

    assert (result["evaluated_samples"], result["available_samples"], result["split"]) == (2, 4, "test")
    assert result["metrics"] == {"image_auroc": 1.0}
    assert sorted(result["details"]["categories"]) == ["cable", "screw"]
    assert result["details"]["categories"]["cable"] == {"auroc": 1.0, "train_images": 3, "test_images": 4, "bank": 1176}


def test_fp32_baseline_feeds_the_onnx_the_nchw_image_and_decodes_its_output(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    baseline = load_script("fp32_baseline_accuracy")
    helper = onnx.helper
    # The graph tiles the NCHW input's first channel to 1536 channels at 28x28, so its rows show the layout received.
    repeats = helper.make_tensor("repeats", onnx.TensorProto.INT64, [4], [1, 1536, 1, 1])
    graph = helper.make_graph(
        [
            helper.make_node("Slice", ["pixel_values", "starts", "ends", "axes"], ["first"]),
            helper.make_node("Tile", ["first", "repeats"], ["patch_features"]),
        ],
        "layout",
        [helper.make_tensor_value_info("pixel_values", onnx.TensorProto.FLOAT, [1, 3, 28, 28])],
        [helper.make_tensor_value_info("patch_features", onnx.TensorProto.FLOAT, [1, 1536, 28, 28])],
        initializer=[
            repeats,
            *(
                helper.make_tensor(name, onnx.TensorProto.INT64, [1], [value])
                for name, value in (("starts", 0), ("ends", 1), ("axes", 1))
            ),
        ],
    )
    model = tmp_path / "reference.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10), model)
    image = np.random.default_rng(0).random((28, 28, 3), dtype=np.float32)

    rows = baseline.onnx_features(model)(image)

    np.testing.assert_array_equal(rows, np.repeat(image[..., :1].reshape(784, 1), 1536, axis=1))


def test_fp32_baseline_scores_with_the_accuracy_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    baseline = load_script("fp32_baseline_accuracy")
    calls = []

    def evaluate(dataset: Path, extract: Callable, limit: int | None) -> dict[str, Any]:
        calls.append((dataset, extract, limit))
        return {"metrics": {"image_auroc": 0.987654}, "details": {"categories": {"bottle": {"auroc": 1.0}}}}

    monkeypatch.setattr(baseline.accuracy, "evaluate", evaluate)
    monkeypatch.setattr(baseline, "onnx_features", lambda onnx: f"session for {onnx.name}")
    output = tmp_path / "fp32-baseline.json"

    baseline.main(
        ["--onnx", "reference.onnx", "--dataset", "mvtec-ad-full=/data/in", "--limit", "5", "--output", str(output)]
    )

    assert calls == [(Path("/data/in"), "session for reference.onnx", 5)]
    assert json.loads(output.read_text()) == {
        "dataset": "mvtec-ad-full",
        "categories": {"bottle": {"auroc": 1.0}},
        "metrics": {"image_auroc": 0.9877},
    }


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
