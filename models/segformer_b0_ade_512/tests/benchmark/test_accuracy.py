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
def pyneat(monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]) -> MagicMock:
    """Keep the native segmentation checks independent of published performance reports."""
    module = MagicMock()
    module.__version__ = "test"
    module.build_info.return_value = {"version": "test"}
    monkeypatch.setitem(sys.modules, "pyneat", module)
    return module


@pytest.fixture
def package_dir(tmp_path: Path) -> Path:
    """An extracted single-build package as the download ZIP lays it out."""
    package = tmp_path / "segformer_b0_ade_512_int8"
    package.mkdir()
    (package / "segformer_b0_ade_512_int8_mpk.tar.gz").touch()
    (package / "licenses").mkdir()
    return package


def _ramp_logits(fp32: ModuleType) -> np.ndarray:
    """Class 1 wins on the left half of the logits and class 0 on the right."""
    logits = np.full((fp32.CLASS_COUNT, fp32.LOGITS_SIZE, fp32.LOGITS_SIZE), -1e3, np.float32)
    column = np.arange(fp32.LOGITS_SIZE, dtype=np.float32)
    logits[0] = column
    logits[1] = fp32.LOGITS_SIZE - 1 - column
    return logits


def _every_class_argmax(fp32: ModuleType, logits: np.ndarray, height: int, width: int) -> np.ndarray:
    """The argmax of all 150 classes interpolated to height x width, without pruning any class."""
    left, right, across = fp32._interpolation(fp32.LOGITS_SIZE, width)
    top, bottom, down = fp32._interpolation(fp32.LOGITS_SIZE, height)
    columns = logits[:, :, left] * (1 - across) + logits[:, :, right] * across
    down = down[None, :, None]
    return (columns[:, top] * (1 - down) + columns[:, bottom] * down).argmax(axis=0)


@pytest.mark.parametrize(
    ("height", "width", "shape"),
    # The same (1, 4, 1) tensor is a row or a column depending on the configured map size.
    [(1, 4, (1, 4, 1)), (4, 1, (1, 4, 1)), (2, 3, (1, 2, 3, 1))],
)
def test_class_map_handles_valid_output_layouts_and_singleton_dimensions(
    load_script: Callable[[str], ModuleType],
    pyneat: MagicMock,
    package_dir: Path,
    height: int,
    width: int,
    shape: tuple[int, ...],
) -> None:
    inference = load_script("inference")
    expected = np.arange(height * width, dtype=np.uint8).reshape(height, width)
    tensor = MagicMock()
    tensor.to_numpy.side_effect = lambda *, copy: expected.reshape(shape).copy()

    with inference.SegformerB0Ade512(package_dir, output_width=width, output_height=height) as segmenter:
        result = segmenter.class_map([tensor])

    np.testing.assert_array_equal(result, expected, strict=True)
    assert result.flags.c_contiguous


@pytest.mark.parametrize(
    ("name", "height", "width"),
    [("scene.jpg", 24, 32), ("scene.png", 800, 1400)],
    ids=["smaller_than_default", "larger_than_default"],
)
def test_cli_saves_lossless_class_index_png_with_image_sized_input_limits(
    load_script: Callable[[str], ModuleType],
    pyneat: MagicMock,
    package_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    height: int,
    width: int,
) -> None:
    cv2 = pytest.importorskip("cv2")
    inference = load_script("inference")
    input_path = tmp_path / name
    output_dir = tmp_path / "masks"
    rgb = np.full((height, width, 3), [10, 20, 30], dtype=np.uint8)
    assert cv2.imwrite(str(input_path), rgb[:, :, ::-1])

    expected_map = np.zeros((720, 1280), dtype=np.uint8)
    expected_map[0, :6] = [0, 1, 2, 77, 148, 149]
    tensor = MagicMock()
    tensor.to_numpy.side_effect = lambda *, copy: expected_map[None].copy() if copy else expected_map[None]
    runner = pyneat.Model.return_value.build.return_value
    runner.run.return_value = [tensor]

    args = ["--model-package-dir", str(package_dir), "--input", str(input_path), "--output", str(output_dir)]
    status = inference.main(args)

    assert status == 0
    saved = output_dir / f"{name}.png"
    assert sorted(output_dir.iterdir()) == [saved]
    assert capsys.readouterr().out.splitlines() == [str(saved)]
    loaded = cv2.imread(str(saved), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(loaded, expected_map, strict=True)
    # The input buffer fits the image, so a photo larger than 1280x720 is accepted.
    options = pyneat.ModelOptions.return_value
    assert (options.preprocess.input_max_width, options.preprocess.input_max_height) == (width, height)


def test_align_to_label_resizes_class_indices_with_nearest_neighbor(
    load_script: Callable[[str], ModuleType],
) -> None:
    pytest.importorskip("PIL.Image")
    accuracy = load_script("accuracy")
    classes = np.array([[0, 149], [7, 149]], dtype=np.uint8)

    same = accuracy.align_to_label(classes, (2, 2))
    upscaled = accuracy.align_to_label(classes, (4, 6))

    assert same is classes
    assert upscaled.shape == (4, 6) and upscaled.dtype == np.uint8
    assert set(np.unique(upscaled).tolist()) <= {0, 7, 149}
    assert (upscaled[:2, :3] == 0).all() and (upscaled[:2, 3:] == 149).all()
    assert (upscaled[2:, :3] == 7).all() and (upscaled[2:, 3:] == 149).all()


def test_accuracy_scores_native_class_maps_on_original_rgb(
    load_script: Callable[[str], ModuleType],
    pyneat: MagicMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_mod = pytest.importorskip("PIL.Image")
    accuracy = load_script("accuracy")
    root = tmp_path / accuracy.DATASET
    (root / "images" / accuracy.SPLIT).mkdir(parents=True)
    (root / "annotations" / accuracy.SPLIT).mkdir(parents=True)
    # One image exceeds 1280x720 to confirm input buffer sizing stays separate from the 1280x720 output map.
    specs = [
        ("ADE_val_00000001", (40, 30), np.array([[0, 1], [2, 1]], dtype=np.uint8)),
        ("ADE_val_00000002", (1400, 800), np.array([[1, 2], [2, 0]], dtype=np.uint8)),
    ]
    for stem, (width, height), label in specs:
        image_mod.new("RGB", (width, height), color=(10, 20, 30)).save(root / "images" / accuracy.SPLIT / f"{stem}.jpg")
        image_mod.fromarray(label).save(root / "annotations" / accuracy.SPLIT / f"{stem}.png")
    monkeypatch.setattr(accuracy, "IMAGES", len(specs))

    # Native 1280x720 class maps whose quadrants align with the 2x2 label grids above via nearest neighbor.
    first_map = np.zeros((720, 1280), dtype=np.uint8)
    first_map[:360, :640] = 99  # ignored by label 0
    first_map[:360, 640:] = 0  # matches label 1 -> class 0
    first_map[360:, :640] = 1  # matches label 2 -> class 1
    first_map[360:, 640:] = 1  # misses label 1 (class 0), predicted class 1
    second_map = np.zeros((720, 1280), dtype=np.uint8)
    second_map[:360, :640] = 0  # matches label 1 -> class 0
    second_map[:360, 640:] = 1  # matches label 2 -> class 1
    second_map[360:, :640] = 1  # matches label 2 -> class 1
    second_map[360:, 640:] = 149  # ignored by label 0

    maps = iter([first_map, second_map])
    runner = pyneat.Model.return_value.build.return_value
    runner.push.return_value = True

    def pull(timeout_ms: int) -> SimpleNamespace:
        payload = next(maps)[None]
        tensor = MagicMock()
        tensor.to_numpy.side_effect = lambda *, copy: payload.copy() if copy else payload
        return SimpleNamespace(tensors=[tensor])

    runner.pull.side_effect = pull
    output_dir = tmp_path / "out"
    mpk = tmp_path / "segformer_b0_ade_512_int8_mpk.tar.gz"
    mpk.touch()
    args = [
        "--mpk",
        f"model={mpk}",
        "--dataset",
        f"{accuracy.DATASET}={tmp_path}",
        "--output",
        str(output_dir),
    ]

    status = accuracy.main(args)

    assert status == 0
    options = pyneat.ModelOptions.return_value
    pyneat.Model.assert_called_once_with(str(mpk), options)
    assert (options.preprocess.input_max_width, options.preprocess.input_max_height) == (1400, 800)
    assert options.semantic_segmentation.enable is True
    assert (options.semantic_segmentation.output_width, options.semantic_segmentation.output_height) == (1280, 720)
    calls = pyneat.Tensor.from_numpy.call_args_list
    for (stem, _, _), call in zip(specs, calls, strict=True):
        with image_mod.open(root / "images" / accuracy.SPLIT / f"{stem}.jpg") as expected:
            np.testing.assert_array_equal(call.args[0], np.asarray(expected), strict=True)

    # Of six labelled pixels, class 0 misses one of three and class 1 has one false positive.
    expected_miou = (2 / 3 + 3 / 4) / 2
    expected_pixel_acc = 5 / 6
    report = json.loads((output_dir / "model-report.json").read_text(encoding="utf-8"))
    dataset_report = report["datasets"][accuracy.DATASET]
    assert dataset_report["evaluated_samples"] == dataset_report["available_samples"] == 2
    assert dataset_report["metrics"]["miou"] == pytest.approx(expected_miou)
    assert dataset_report["details"]["pixel_accuracy"] == round(expected_pixel_acc, 4)
    assert dataset_report["details"]["classes_present"] == 2


def class_map(frame: np.ndarray) -> SimpleNamespace:
    """The double's 4x4 native map for a frame: its first pixel's class on the left, its width's class on the right."""
    classes = np.empty((4, 4), np.uint8)
    classes[:, :2] = frame[0, 0, 0] % 150
    classes[:, 2:] = frame.shape[1] % 150
    return SimpleNamespace(to_numpy=lambda copy: classes[None].copy())


class FakeRunner:
    """Replaces only the device runner: push queues a frame, pull returns its class map in push order."""

    def __init__(self) -> None:
        self.queued: deque[np.ndarray] = deque()

    def push(self, tensors: list[np.ndarray]) -> bool:
        self.queued.append(tensors[0])
        return True

    def pull(self, timeout_ms: int) -> SimpleNamespace | None:
        return SimpleNamespace(tensors=[class_map(self.queued.popleft())]) if self.queued else None

    def run(self, tensors: list[np.ndarray], timeout_ms: int) -> list[SimpleNamespace]:
        return [class_map(tensors[0])]

    def close_input(self) -> None:
        pass

    def close(self) -> None:
        pass


@pytest.fixture
def runner(pyneat: MagicMock) -> FakeRunner:
    """Feed the runner the frame itself, as a copy, so its class maps depend on each input."""
    device = FakeRunner()
    pyneat.Tensor.from_numpy.side_effect = lambda array, **_: array.copy()
    pyneat.Model.return_value.build.return_value = device
    return device


@pytest.fixture
def ade_samples(tmp_path: Path) -> Callable[..., tuple[Path, list[Path]]]:
    """Write one PNG image and one label map per (height, width, first channel) and return the root and images."""
    image_mod = pytest.importorskip("PIL.Image")
    root = tmp_path / "ade20k-val"
    (root / "images" / "validation").mkdir(parents=True)
    (root / "annotations" / "validation").mkdir(parents=True)

    def write(*shapes: tuple[int, int, int]) -> tuple[Path, list[Path]]:
        images = []
        for index, (height, width, value) in enumerate(shapes, start=1):
            image = root / "images" / "validation" / f"ADE_val_{index:08d}.png"
            image_mod.fromarray(np.full((height, width, 3), [value, 2, 1], np.uint8)).save(image)
            label = (np.arange(height * width).reshape(height, width) % 4).astype(np.uint8)
            image_mod.fromarray(label).save(root / "annotations" / "validation" / f"{image.stem}.png")
            images.append(image)
        return root, images

    return write


def test_queued_predictions_match_synchronous_infer(load_script, runner, package_dir, ade_samples) -> None:
    accuracy = load_script("accuracy")
    # Mixed geometry and one image past the queue depth.
    root, images = ade_samples((6, 8, 1), (10, 3, 0), (5, 7, 2), (8, 6, 1), (9, 9, 3))

    with load_script("inference").SegformerB0Ade512(package_dir, output_width=4, output_height=4) as model:
        counts, _ = accuracy.predict(model, root, images)
        expected = np.zeros_like(counts)
        for image in images:
            with accuracy.Image.open(image) as source:
                classes = model.infer(np.asarray(source.convert("RGB")))
            label = accuracy.label_map(root, image)
            expected += accuracy.confusion(accuracy.align_to_label(classes, label.shape), label)

    np.testing.assert_array_equal(counts, expected, strict=True)
    # Every labelled pixel is scored once, and the maps differ by image, so a reordered result would not match.
    assert counts.sum() == sum(np.count_nonzero(accuracy.label_map(root, image)) for image in images)


def test_miou_ignores_unlabelled_pixels_and_averages_the_present_classes(
    load_script: Callable[[str], ModuleType],
) -> None:
    accuracy = load_script("accuracy")
    # Label 0 is unlabelled. Labels 1 and 2 are classes 0 and 1.
    label = np.array([[0, 1, 1], [2, 2, 1]], np.uint8)
    classes = np.array([[7, 0, 1], [1, 1, 0]], np.uint8)

    counts = accuracy.confusion(classes, label)
    measured = accuracy.evaluate(counts)

    # Class 0: 2 hits of 3 labelled, plus no false hits (union 3). Class 1: 2 hits of 2, plus 1 false hit (union 3).
    assert counts.sum() == 5
    assert measured["miou"] == pytest.approx((2 / 3 + 2 / 3) / 2)
    assert measured["pixel_accuracy"] == pytest.approx(4 / 5)
    assert measured["classes"] == 2


def test_confusion_rejects_mismatched_or_out_of_range_values(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")

    with pytest.raises(ValueError, match="differ in size"):
        accuracy.confusion(np.zeros((2, 2), np.uint8), np.zeros((2, 3), np.uint8))
    with pytest.raises(ValueError, match="label values"):
        accuracy.confusion(np.zeros((1, 1), np.uint8), np.full((1, 1), 151, np.uint8))
    with pytest.raises(ValueError, match="predicted class values"):
        accuracy.confusion(np.full((1, 1), 150, np.uint8), np.ones((1, 1), np.uint8))


def test_load_dataset_pairs_each_image_with_its_label_map(
    load_script: Callable[[str], ModuleType], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The DevKit's test environment has no Pillow.
    image = pytest.importorskip("PIL.Image")
    accuracy = load_script("accuracy")
    root = tmp_path / accuracy.DATASET
    for folder, suffix in (("images", "jpg"), ("annotations", "png")):
        (root / folder / accuracy.SPLIT).mkdir(parents=True)
        for name in ("ADE_val_00000002", "ADE_val_00000001"):
            image.new("L", (4, 3)).save(root / folder / accuracy.SPLIT / f"{name}.{suffix}")

    monkeypatch.setattr(accuracy, "IMAGES", 2)

    # The archive's top folder or the folder itself.
    for directory in (tmp_path, root):
        found_root, images, available = accuracy.load_dataset(directory, limit=None)
        assert available == 2
        assert found_root == root
        assert [image.stem for image in images] == ["ADE_val_00000001", "ADE_val_00000002"]
    assert accuracy.label_map(root, images[0]).shape == (3, 4)
    (root / "annotations" / accuracy.SPLIT / "ADE_val_00000002.png").unlink()
    with pytest.raises(SystemExit, match="label map"):
        accuracy.load_dataset(tmp_path, limit=None)


def test_fp32_segment_interpolates_the_logits_before_the_argmax(load_script: Callable[[str], ModuleType]) -> None:
    fp32 = load_script("fp32_baseline_accuracy")

    classes = fp32.segment(_ramp_logits(fp32), 40, 256)

    # At twice the width, output column i samples logit column (i + 0.5) / 2 - 0.5.
    # The classes tie at logit column 63.5, halfway between output columns 127 and 128.
    assert classes.shape == (40, 256) and classes.dtype == np.uint8
    assert (classes[:, :128] == 1).all() and (classes[:, 128:] == 0).all()


def test_fp32_segment_interpolates_only_classes_that_can_win_and_gets_the_same_argmax(
    load_script: Callable[[str], ModuleType],
) -> None:
    fp32 = load_script("fp32_baseline_accuracy")
    rng = np.random.default_rng(0)
    size = (fp32.CLASS_COUNT, fp32.LOGITS_SIZE, fp32.LOGITS_SIZE)
    noisy = rng.standard_normal(size).astype(np.float32)
    # Like a trained model's: four classes own regions, and the classes absent from the image sit far below them.
    peaked = rng.standard_normal(size).astype(np.float32) - 20
    regions = rng.integers(0, 4, (fp32.LOGITS_SIZE // 16, fp32.LOGITS_SIZE // 16)).repeat(16, 0).repeat(16, 1)
    owners = [3, 40, 77, 149]
    for index, owner in enumerate(owners):
        peaked[owner] = rng.standard_normal(size[1:]) + 10 * (regions == index)

    assert len(fp32.candidate_classes(noisy)) == fp32.CLASS_COUNT
    assert list(fp32.candidate_classes(peaked)) == owners
    for logits in (noisy, peaked):
        for height, width in ((70, 90), (300, 201)):
            np.testing.assert_array_equal(
                fp32.segment(logits, height, width), _every_class_argmax(fp32, logits, height, width)
            )


def test_fp32_segment_keeps_the_lowest_class_id_on_ties(load_script: Callable[[str], ModuleType]) -> None:
    fp32 = load_script("fp32_baseline_accuracy")
    logits = _ramp_logits(fp32)
    logits[7] = logits[0]
    logits[149] = logits[1]

    classes = fp32.segment(logits, 3, 5)

    expected = np.tile(np.array([1, 1, 0, 0, 0], np.uint8), (3, 1))
    np.testing.assert_array_equal(classes, expected, strict=True)


def test_fp32_logits_come_back_channels_first_from_either_layout(load_script: Callable[[str], ModuleType]) -> None:
    fp32 = load_script("fp32_baseline_accuracy")
    logits = _ramp_logits(fp32)

    np.testing.assert_array_equal(fp32.channels_first(logits[None]), logits)
    np.testing.assert_array_equal(fp32.channels_first(logits.transpose(1, 2, 0)[None]), logits)


def test_fp32_baseline_cli_scores_onnx_logits_and_writes_json(
    load_script: Callable[[str], ModuleType],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    image_mod = pytest.importorskip("PIL.Image")
    accuracy = load_script("accuracy")
    calibration = load_script("calibration")
    fp32 = load_script("fp32_baseline_accuracy")
    assert fp32.IMAGE_SIZE == calibration.IMAGE_SIZE

    root = tmp_path / accuracy.DATASET
    (root / "images" / accuracy.SPLIT).mkdir(parents=True)
    (root / "annotations" / accuracy.SPLIT).mkdir(parents=True)
    image_mod.new("RGB", (20, 10), color=(128, 64, 32)).save(root / "images" / accuracy.SPLIT / "ADE_val_00000001.jpg")
    # Left half is label 2 (class 1), right half is label 1 (class 0) — exact match for _ramp_logits.
    label = np.zeros((10, 20), dtype=np.uint8)
    label[:, :10] = 2
    label[:, 10:] = 1
    image_mod.fromarray(label).save(root / "annotations" / accuracy.SPLIT / "ADE_val_00000001.png")
    monkeypatch.setattr(accuracy, "IMAGES", 1)

    seen_shapes: list[tuple[int, ...]] = []
    session = MagicMock()
    session.get_inputs.return_value = [SimpleNamespace(name="pixel_values")]

    def run_onnx(_outputs: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        seen_shapes.append(feed["pixel_values"].shape)
        return [_ramp_logits(fp32)[None]]

    session.run.side_effect = run_onnx
    onnxruntime_stub = SimpleNamespace(__version__="test-ort", InferenceSession=MagicMock(return_value=session))
    monkeypatch.setattr(fp32, "ort", onnxruntime_stub)

    output_file = tmp_path / "fp32.json"
    status = fp32.main(
        ["--onnx", "model.onnx", "--dataset", f"{accuracy.DATASET}={tmp_path}", "--output", str(output_file)]
    )

    assert status == 0
    assert seen_shapes == [(1, 3, 512, 512)]
    payload = json.loads(output_file.read_text(encoding="utf-8"))
    assert payload == {
        "dataset": accuracy.DATASET,
        "images": 1,
        "metrics": {"miou": 1.0, "pixel_accuracy": 1.0},
    }
    captured = capsys.readouterr()
    assert json.loads(captured.out.strip()) == {"miou": 1.0, "pixel_accuracy": 1.0}
    assert "ONNX Runtime" in captured.err


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    result = accuracy["datasets"]["ade20k-val"]
    assert result["evaluated_samples"] == result["available_samples"] == 2000
