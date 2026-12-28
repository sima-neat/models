from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

EMBEDDING_DIM = 1536
PATCHES = 49


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def _photo(height: int, width: int) -> np.ndarray:
    """A smooth gradient with texture, so the resize shows in every pixel."""
    rows, columns = np.mgrid[0:height, 0:width]
    red = (rows * 255 // max(height - 1, 1)).astype(np.uint8)
    green = (columns * 255 // max(width - 1, 1)).astype(np.uint8)
    blue = ((rows * 7 + columns * 13) % 256).astype(np.uint8)
    return np.stack([red, green, blue], axis=-1)


def _embeddings(image: np.ndarray) -> list[np.ndarray]:
    """A class embedding seeded by every input byte, so a wrong or reordered input changes it, then the patches."""
    seed = int.from_bytes(hashlib.sha256(image.tobytes()).digest()[:8], "little")
    class_embedding = np.random.default_rng(seed).standard_normal((1, EMBEDDING_DIM)).astype(np.float32)
    return [class_embedding, np.ones((1, PATCHES, EMBEDDING_DIM), np.float32)]


def _write_dataset(root: Path, images: list[np.ndarray], labels: list[int]) -> list[str]:
    """PNGs under val2012/ with a labels file of all 1,000 classes. Returns their dataset names in order."""
    from PIL import Image

    names = [f"val2012/{index:02d}.png" for index in range(len(images))]
    (root / "val2012").mkdir(parents=True)
    for name, image in zip(names, images, strict=True):
        Image.fromarray(image).save(root / name)
    document = {
        "categories": [{"id": index} for index in range(1000)],
        "images": [{"id": index, "file_name": Path(name).name} for index, name in enumerate(names)],
        "annotations": [{"image_id": index, "category_id": label} for index, label in enumerate(labels)],
    }
    (root / "annotations").mkdir()
    (root / "annotations" / "labels_val2012.json").write_text(json.dumps(document), encoding="utf-8")
    return names


def _package(root: Path) -> Path:
    package = root / "dinov3_convnext_large_w8a16"
    package.mkdir()
    (package / "dinov3_convnext_large_w8a16_mpk.tar.gz").touch()
    return package


def _embedding_onnx(path: Path) -> Path:
    """An ONNX whose class embedding is its NCHW input of any size."""
    onnx = pytest.importorskip("onnx")
    helper = onnx.helper
    nodes = [
        helper.make_node("Identity", ["pixel_values"], ["class_embedding"]),
        helper.make_node("Transpose", ["pixel_values"], ["patch_embeddings"], perm=[0, 2, 3, 1]),
    ]
    shape = [1, 3, "height", "width"]
    graph = helper.make_graph(
        nodes,
        "layout",
        [helper.make_tensor_value_info("pixel_values", onnx.TensorProto.FLOAT, shape)],
        [
            helper.make_tensor_value_info("class_embedding", onnx.TensorProto.FLOAT, shape),
            helper.make_tensor_value_info("patch_embeddings", onnx.TensorProto.FLOAT, [1, "height", "width", 3]),
        ],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10), path)
    return path


def test_knn_scores_each_image_by_its_nearest_other_images(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("accuracy")
    monkeypatch.setattr(script, "NEIGHBOURS", 2)
    # Blocks and tiles smaller than the set, so the scoring crosses their edges.
    monkeypatch.setattr(script, "BLOCK", 3)
    monkeypatch.setattr(script, "TILE", 2)
    # Three images near each of two directions, and one image of class 1 whose nearest images are of class 0.
    embeddings = np.asarray(
        [[1, 0], [1, 0.02], [1, -0.02], [0, 1], [0.02, 1], [-0.02, 1], [1, 0.3]], dtype=np.float32
    ) * np.asarray([[1], [5], [0.2], [1], [3], [1], [2]], dtype=np.float32)
    classes = np.asarray([0, 0, 0, 1, 1, 1, 1])

    # Vector lengths do not matter, and the misplaced image is the only wrong one.
    assert script.knn_top1(embeddings, classes) == pytest.approx(6 / 7)


def test_knn_never_counts_an_image_as_its_own_neighbour(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("accuracy")
    monkeypatch.setattr(script, "NEIGHBOURS", 1)
    # Each image's only other neighbours belong to the other class.
    embeddings = np.asarray([[1, 0], [0.9, 0.1], [0, 1]], dtype=np.float32)

    assert script.knn_top1(embeddings, np.asarray([0, 1, 0])) == 0.0


def test_a_limit_selects_every_image_of_a_seeded_sample_of_classes(load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("accuracy")
    # Three images of each of four classes.
    labels = {f"val2012/{index:02}.JPEG": index % 4 for index in range(12)}

    names = script.evaluated_names(labels, 6)

    classes = {labels[name] for name in names}
    assert len(classes) == 2
    assert names == [name for name in sorted(labels) if labels[name] in classes]
    assert script.evaluated_names(labels, None) == sorted(labels)


def test_5000_images_are_the_100_classes_of_the_published_scores(load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("accuracy")
    # ImageNet val: 50 images of each of 1,000 classes.
    labels = {f"val2012/{index:05}.JPEG": index % 1000 for index in range(50000)}

    names = script.evaluated_names(labels, 5000)

    # The classes the published scores and the FP32 baseline were measured on.
    assert {labels[name] for name in names} == set(random.Random(0).sample(range(1000), 100))


def test_an_image_over_neats_limit_keeps_its_view(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, tmp_path: Path
) -> None:
    pytest.importorskip("cv2")
    pil_image = pytest.importorskip("PIL.Image")
    pyneat_runners(_embeddings)
    inference = load_script("inference")
    # The size of two val2012 images. Stripes 200 pixels wide move visibly when the view shifts.
    columns = np.arange(4288) // 200 % 2 * 255
    image = np.ascontiguousarray(np.broadcast_to(columns[None, :, None], (2848, 4288, 3)).astype(np.uint8))

    embedder = inference.Dinov3ConvnextLarge(_package(tmp_path), max_frame_width=4096, max_frame_height=4096)
    source = embedder.frame_tensor(image).array

    assert max(source.shape) <= 4096
    views = [
        np.asarray(pil_image.fromarray(pixels).resize((224, 224), pil_image.Resampling.BILINEAR), np.float32)
        for pixels in (source, image)
    ]
    assert np.abs(views[0] - views[1]).mean() < 0.5


def test_queued_embeddings_match_synchronous_infer(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, tmp_path: Path
) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("PIL")
    runners = pyneat_runners(_embeddings)
    accuracy, inference = load_script("accuracy"), load_script("inference")
    # Mixed geometry. Six images fill the queue of four and leave a partial tail.
    images = [_photo(*size) for size in [(375, 500), (700, 1200), (48, 32), (224, 224), (20, 260), (600, 90)]]
    names = _write_dataset(tmp_path, images, [0] * len(images))

    with inference.Dinov3ConvnextLarge(_package(tmp_path)) as model:
        embeddings, _ = accuracy.predict(model, tmp_path, names)
        expected = [model.infer(image).class_embedding for image in images]

    np.testing.assert_array_equal(embeddings, np.stack(expected), strict=True)
    for (pushed,), image in zip(runners[0].inputs, images, strict=True):
        np.testing.assert_array_equal(pushed, image)


def test_infer_finds_the_class_embedding_by_size_and_keeps_it(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, tmp_path: Path
) -> None:
    pytest.importorskip("cv2")
    class_embedding = np.arange(1, EMBEDDING_DIM + 1, dtype=np.float32).reshape(1, EMBEDDING_DIM)
    patches = np.full((1, PATCHES, EMBEDDING_DIM), 2, np.float32)
    # Patches first: the class embedding is told apart by its size.
    pyneat_runners(lambda image: [patches, class_embedding])

    with load_script("inference").Dinov3ConvnextLarge(_package(tmp_path)) as embedder:
        result = embedder.infer(_photo(40, 50))
        class_embedding += 1  # The runner writes its next result into the same buffer.

    np.testing.assert_array_equal(result.class_embedding, np.arange(1, EMBEDDING_DIM + 1, dtype=np.float32))
    np.testing.assert_array_equal(result.patch_embeddings, np.full((PATCHES, EMBEDDING_DIM), 2, np.float32))


def test_inference_cli_prints_the_embeddings_of_one_image(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    class_embedding = np.zeros((1, EMBEDDING_DIM), np.float32)
    class_embedding[0, :2] = (3, 4)
    runners = pyneat_runners(lambda image: [class_embedding, np.ones((1, PATCHES, EMBEDDING_DIM), np.float32)])
    package = _package(tmp_path)
    # Larger than the class's default 1280x720: the CLI sizes the model for its image.
    photo = _photo(800, 1400)
    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), photo[..., ::-1])

    assert load_script("inference").main(["--model-package-dir", str(package), "--input", str(image)]) == 0

    np.testing.assert_array_equal(runners[0].inputs, [[photo]])
    assert capsys.readouterr().out == (
        f"class_embedding=({EMBEDDING_DIM},) norm=5.000 patch_embeddings=({PATCHES}, {EMBEDDING_DIM})\n"
    )


def test_baseline_feeds_the_onnx_the_nchw_image_and_reads_the_class_embedding(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    ort = pytest.importorskip("onnxruntime")
    baseline = load_script("baseline_accuracy")
    session = ort.InferenceSession(str(_embedding_onnx(tmp_path / "model.onnx")), providers=["CPUExecutionProvider"])
    image = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)

    embedding = baseline.class_embedding(session)(image)

    np.testing.assert_array_equal(embedding, image.transpose(2, 0, 1).reshape(-1))


def test_baseline_scores_the_onnx_on_a_sample_of_classes(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("PIL")
    baseline = load_script("baseline_accuracy")
    monkeypatch.setattr(baseline.accuracy, "NEIGHBOURS", 1)
    session = ort.InferenceSession(str(_embedding_onnx(tmp_path / "model.onnx")), providers=["CPUExecutionProvider"])
    # Three shades of each of four colours, one colour per class, so each image's nearest image shares its class.
    colours = [(220, 20, 20), (20, 220, 20), (20, 20, 220), (220, 220, 20)]
    images = [np.full((16, 16, 3), np.add(colour, shade), np.uint8) for shade in (-10, 0, 10) for colour in colours]
    _write_dataset(tmp_path / "imagenet", images, [index % 4 for index in range(12)])

    result = baseline.accuracy.evaluate(tmp_path / "imagenet", baseline.class_embedding(session), 6)

    assert (result["evaluated_samples"], result["metrics"]) == (6, {"knn_top1_accuracy": 1.0})
