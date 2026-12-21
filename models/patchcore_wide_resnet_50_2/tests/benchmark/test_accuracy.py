from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

GRID, FEATURES = 28, 1536
PATCHES = GRID * GRID


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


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


def _photo(height: int, width: int) -> np.ndarray:
    """A smooth gradient with texture, so a wrong or reordered input changes every prediction."""
    rows, columns = np.mgrid[0:height, 0:width]
    red = (rows * 255 // max(height - 1, 1)).astype(np.uint8)
    green = (columns * 255 // max(width - 1, 1)).astype(np.uint8)
    blue = ((rows * 7 + columns * 13) % 256).astype(np.uint8)
    return np.stack([red, green, blue], axis=-1)


def _grid(image: np.ndarray) -> list[np.ndarray]:
    """A channels-last grid of patch features seeded by every input byte, as the MPK returns it."""
    seed = int.from_bytes(hashlib.sha256(image.tobytes()).digest()[:8], "little")
    return [np.random.default_rng(seed).standard_normal((1, GRID, GRID, FEATURES)).astype(np.float32)]


def _package(root: Path) -> Path:
    package = root / "patchcore_wide_resnet_50_2_w16a16"
    package.mkdir()
    (package / "patchcore_wide_resnet_50_2_w16a16_mpk.tar.gz").touch()
    return package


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


def test_image_score_follows_the_papers_equation_7(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("accuracy")
    bank = np.asarray([[0, 0], [1, 0], [0, 1], [5, 5]], dtype=np.float32)
    norms = np.einsum("ij,ij->i", bank, bank)
    # The second patch is 3 from its match, [0, 0]; that match's 3 nearest bank rows are itself, [1, 0] and [0, 1].
    patches = np.asarray([[0.9, 0.1], [-3, 0]], dtype=np.float32)
    support = np.asarray([3.0, 4.0, np.sqrt(10)])
    weight = 1 - np.exp(support[0]) / np.exp(support).sum()
    monkeypatch.setattr(script, "NEIGHBOURS", 3)

    score = script.image_score(patches, bank, norms)

    assert score == pytest.approx(weight * 3, rel=1e-5)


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
    def extract(paths: Sequence[Path]) -> np.ndarray:
        defects = [path.read_bytes()[0] % 2 for path in paths]
        return np.concatenate([np.full((PATCHES, FEATURES), 3.0 * defect, np.float16) for defect in defects])

    result = script.evaluate(dataset, extract, 2)

    assert (result["evaluated_samples"], result["available_samples"], result["split"]) == (2, 4, "test")
    assert result["metrics"] == {"image_auroc": 1.0}
    assert sorted(result["details"]["categories"]) == ["cable", "screw"]
    assert result["details"]["categories"]["cable"] == {"auroc": 1.0, "train_images": 3, "test_images": 4, "bank": 1176}


def test_queued_patch_features_match_synchronous_infer(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, tmp_path: Path
) -> None:
    cv2 = pytest.importorskip("cv2")
    runners = pyneat_runners(_grid)
    accuracy, inference = load_script("accuracy"), load_script("inference")
    # Mixed geometry. Six images fill the queue of four and leave a partial tail.
    images = [_photo(*size) for size in [(900, 900), (1024, 1024), (48, 32), (224, 224), (20, 260), (700, 1100)]]
    paths = []
    for index, image in enumerate(images):
        paths.append(tmp_path / f"{index:03}.png")
        assert cv2.imwrite(str(paths[-1]), image[..., ::-1])

    with inference.PatchcoreWideResnet_50_2(_package(tmp_path), max_frame_width=4096, max_frame_height=4096) as model:
        features = accuracy.predict(model, paths)
        expected = [model.infer(image) for image in images]

    assert features.dtype == np.float16
    np.testing.assert_array_equal(features, np.concatenate(expected).astype(np.float16), strict=True)
    for (pushed,), image in zip(runners[0].inputs, images, strict=True):
        np.testing.assert_array_equal(pushed, image)


@pytest.mark.parametrize("layout", ["channels_last", "channels_first"])
def test_infer_returns_one_row_per_patch_and_keeps_it(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, tmp_path: Path, layout: str
) -> None:
    pytest.importorskip("cv2")
    grid = np.arange(PATCHES * FEATURES, dtype=np.float32).reshape(1, GRID, GRID, FEATURES)
    output = grid if layout == "channels_last" else grid.transpose(0, 3, 1, 2)
    pyneat_runners(lambda image: [output])

    with load_script("inference").PatchcoreWideResnet_50_2(_package(tmp_path)) as extractor:
        features = extractor.infer(_photo(40, 50))
        output += 1  # The runner writes its next result into the same buffer.

    np.testing.assert_array_equal(features, np.arange(PATCHES * FEATURES, dtype=np.float32).reshape(PATCHES, FEATURES))


@pytest.mark.parametrize(
    ("output", "message"),
    [
        (np.ones((1, 14, 14, FEATURES), np.float32), "patch features"),
        (np.full((1, GRID, GRID, FEATURES), np.nan, np.float32), "invalid patch features"),
        (np.ones((1, GRID, GRID, FEATURES), np.float16), "patch features"),
    ],
)
def test_infer_rejects_another_shape_dtype_or_non_finite_features(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, tmp_path: Path, output: np.ndarray, message: str
) -> None:
    pytest.importorskip("cv2")
    pyneat_runners(lambda image: [output])

    with load_script("inference").PatchcoreWideResnet_50_2(_package(tmp_path)) as extractor:
        with pytest.raises(RuntimeError, match=message):
            extractor.infer(_photo(40, 50))


def test_inference_cli_prints_the_patch_features_of_one_image(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    grid = np.zeros((1, GRID, GRID, FEATURES), np.float32)
    grid[..., :2] = (3, 4)
    runners = pyneat_runners(lambda image: [grid])
    package = _package(tmp_path)
    # Larger than the class's default 1280x720: the CLI sizes the model for its image.
    photo = _photo(800, 1400)
    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), photo[..., ::-1])

    assert load_script("inference").main(["--model-package-dir", str(package), "--input", str(image)]) == 0

    np.testing.assert_array_equal(runners[0].inputs, [[photo]])
    assert capsys.readouterr().out == f"patch_features=({PATCHES}, {FEATURES}) norm min=5.000 max=5.000\n"


def _tiling_onnx(path: Path) -> Path:
    """An ONNX that tiles its NCHW input's first channel to 1536 channels, so its rows show the layout received."""
    onnx = pytest.importorskip("onnx")
    helper = onnx.helper
    repeats = helper.make_tensor("repeats", onnx.TensorProto.INT64, [4], [1, FEATURES, 1, 1])
    graph = helper.make_graph(
        [
            helper.make_node("Slice", ["pixel_values", "starts", "ends", "axes"], ["first"]),
            helper.make_node("Resize", ["first", "", "", "sizes"], ["small"], mode="nearest"),
            helper.make_node("Tile", ["small", "repeats"], ["patch_features"]),
        ],
        "layout",
        [helper.make_tensor_value_info("pixel_values", onnx.TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("patch_features", onnx.TensorProto.FLOAT, [1, FEATURES, GRID, GRID])],
        initializer=[
            repeats,
            helper.make_tensor("sizes", onnx.TensorProto.INT64, [4], [1, 1, GRID, GRID]),
            *(
                helper.make_tensor(name, onnx.TensorProto.INT64, [1], [value])
                for name, value in (("starts", 0), ("ends", 1), ("axes", 1))
            ),
        ],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10), path)
    return path


def test_baseline_feeds_the_onnx_the_nchw_image_and_reads_one_row_per_patch(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    ort = pytest.importorskip("onnxruntime")
    baseline = load_script("baseline_accuracy")
    session = ort.InferenceSession(str(_tiling_onnx(tmp_path / "model.onnx")), providers=["CPUExecutionProvider"])
    images = {
        name: np.random.default_rng(index).random((224, 224, 3), dtype=np.float32)
        for index, name in enumerate(("a", "b"))
    }
    monkeypatch.setattr(baseline, "preprocess_image", lambda content: images[content.decode()])
    paths = []
    for name in images:
        paths.append(tmp_path / f"{name}.png")
        paths[-1].write_text(name)

    features = baseline.patch_features(session)(paths)

    # Each patch row holds its grid cell's value of the first channel in every feature.
    for index, image in enumerate(images.values()):
        (grid,) = session.run(None, {"pixel_values": image.transpose(2, 0, 1)[None]})
        cells = grid[0, 0].reshape(PATCHES, 1)
        rows = features[index * PATCHES : (index + 1) * PATCHES]
        np.testing.assert_array_equal(rows, np.repeat(cells, FEATURES, axis=1).astype(np.float16))
