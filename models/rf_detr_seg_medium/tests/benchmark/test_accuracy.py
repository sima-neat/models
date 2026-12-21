from __future__ import annotations

import io
import sys
import weakref
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

CLASS = "RfDetrSegMedium"
# Proposals the backbone scores, the decoder's queries, and the side of its mask logits.
PROPOSALS, QUERIES, MASK_SIZE = 1296, 200, 108
QUERY = 3
CATEGORY = 18
MPKS = ("rf_detr_seg_medium_w8a16_w16a16_backbone_mpk.tar.gz", "rf_detr_seg_medium_w8a16_w16a16_decoder_mpk.tar.gz")
OTHER_DECODER = "rf_detr_seg_medium_w8a16_w8a8_mixed_decoder_mpk.tar.gz"


def write_package(directory: Path, *names: str) -> Path:
    """An extracted package folder holding empty MPKs with these names."""
    directory.mkdir(exist_ok=True)
    for name in names:
        (directory / name).touch()
    return directory


def _photo(height: int, width: int) -> np.ndarray:
    """A smooth gradient with texture, so the resize and normalization show in every pixel."""
    rows, columns = np.mgrid[0:height, 0:width]
    red = (rows * 255 // max(height - 1, 1)).astype(np.uint8)
    green = (columns * 255 // max(width - 1, 1)).astype(np.uint8)
    blue = ((rows * 7 + columns * 13) % 256).astype(np.uint8)
    return np.stack([red, green, blue], axis=-1)


def fake_encode(binary: np.ndarray) -> list[dict[str, Any]]:
    """RLE encoding stand-in that keeps each mask, so a test can compare them."""
    assert binary.dtype == np.uint8 and binary.ndim == 3 and binary.flags.f_contiguous
    return [{"mask": binary[:, :, index].copy()} for index in range(binary.shape[2])]


def _encode_masks_in_threads(accuracy: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """Threads stand in for the spawned decoder processes, which cannot see the PyNeat and mask_util stand-ins."""

    def pool(workers: int, mp_context: Any) -> ThreadPoolExecutor:
        assert mp_context.get_start_method() == "spawn"
        return ThreadPoolExecutor(workers)

    monkeypatch.setattr(accuracy, "ProcessPoolExecutor", pool)
    monkeypatch.setattr(accuracy, "mask_util", SimpleNamespace(encode=fake_encode))


@pytest.fixture
def package(tmp_path: Path) -> Path:
    return write_package(tmp_path / "package", *MPKS)


@pytest.fixture
def outputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decoder outputs in the MPK layout where QUERY finds CATEGORY, with its mask over the top half."""
    dets = np.full((1, QUERIES, 4), 0.1, dtype=np.float32)
    dets[0, QUERY] = [0.5, 0.25, 0.5, 0.5]
    labels = np.full((1, QUERIES, 91), -20.0, dtype=np.float32)
    labels[0, QUERY, [CATEGORY, 12]] = [4.0, 5.0]
    masks = np.full((MASK_SIZE, MASK_SIZE, QUERIES), -5.0, dtype=np.float32)
    masks[: MASK_SIZE // 2, :, QUERY] = 5.0
    return dets, labels, masks


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch, outputs: tuple[np.ndarray, np.ndarray, np.ndarray]):
    """PyNeat whose backbone and decoder runners return the same output arrays on every run."""
    pytest.importorskip("cv2")
    pytest.importorskip("PIL")
    pyneat = MagicMock(__version__="test")
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    models = {"backbone": MagicMock(), "decoder": MagicMock()}
    pyneat.Model.side_effect = lambda path, *args: models[path.removesuffix("_mpk.tar.gz").rpartition("_")[2]]

    def tensor(array: np.ndarray) -> MagicMock:
        return MagicMock(**{"to_numpy.return_value": array})

    scores = np.arange(PROPOSALS, dtype=np.float32)[None, :]
    boxes = np.ones((1, PROPOSALS, 4), dtype=np.float32)
    dets, labels, masks = outputs
    models["backbone"].build.return_value.run.return_value = [MagicMock(), tensor(scores), tensor(boxes)]
    models["decoder"].build.return_value.run.return_value = [tensor(dets), tensor(labels), tensor(masks[None])]
    return pyneat


def test_cpu_proposals_match_calibration(load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("PIL")
    segmenter = getattr(load_script("inference"), CLASS)
    calibration = load_script("calibration")
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(1, PROPOSALS)).astype(np.float32)
    scores[0, :3] = 100.0  # Equal scores keep the lower proposal index first.
    boxes = rng.uniform(size=(1, PROPOSALS, 4)).astype(np.float32)

    selected = segmenter.select_top_proposals(scores, boxes)

    assert segmenter.QUERY_COUNT == calibration.QUERY_COUNT
    np.testing.assert_array_equal(selected, calibration.select_top_proposals(scores, boxes))


# COCO val2017 shapes: one the resize shrinks, which Pillow antialiases, and one it enlarges.
@pytest.mark.parametrize(("height", "width"), [(427, 640), (120, 160)])
def test_baseline_preprocessing_matches_calibration(load_script, height, width) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    pil_image = pytest.importorskip("PIL.Image")
    segmenter = getattr(load_script("baseline_accuracy"), f"Fp32{CLASS}")
    buffer = io.BytesIO()
    pil_image.fromarray(_photo(height, width)).save(buffer, "JPEG", quality=90)
    jpeg = buffer.getvalue()
    with pil_image.open(io.BytesIO(jpeg)) as source:
        decoded = np.asarray(source.convert("RGB"))

    prepared = segmenter.prepare_image(decoded)

    assert prepared.shape == (segmenter.IMAGE_SIZE, segmenter.IMAGE_SIZE, 3)
    np.testing.assert_array_equal(prepared, load_script("calibration").preprocess_image(jpeg).transpose(1, 2, 0))


def test_decode_scales_the_box_and_resizes_the_mask_after_dropping_unused_categories(load_script, outputs) -> None:
    pytest.importorskip("cv2")
    segmenter = getattr(load_script("inference"), CLASS)
    dets, labels, masks = outputs
    labels[0, QUERY, list(segmenter.UNUSED_CATEGORIES)] = 6.0

    result = segmenter.decode(dets, labels, masks, 200, 100, top_k=1, score_threshold=0.001)

    np.testing.assert_allclose(result.boxes, [[50.0, 0.0, 150.0, 50.0]], rtol=1e-5)
    np.testing.assert_allclose(result.scores, [1 / (1 + np.exp(-4.0))], rtol=1e-5)
    np.testing.assert_array_equal(result.category_ids, [CATEGORY])
    expected_mask = np.zeros((1, 100, 200), dtype=bool)
    expected_mask[0, :50, :] = True
    np.testing.assert_array_equal(result.masks, expected_mask)


def test_decode_ranks_pairs_before_filtering_and_keeps_masks_with_their_queries(load_script, outputs) -> None:
    pytest.importorskip("cv2")
    segmenter = getattr(load_script("inference"), CLASS)
    dets, labels, masks = outputs
    # Unused category 12 fills every ranked pair, ahead of QUERY's CATEGORY.
    crowded = np.full_like(labels, -20.0)
    crowded[0, :, 12] = 5.0
    crowded[0, QUERY, CATEGORY] = 4.0
    # More detections than one resize chunk, alternating top-half and bottom-half masks, in score order, with
    # boxes larger than the image.
    count = segmenter.MASK_CHUNK + 8
    oversized = np.full_like(dets, [0.5, 0.5, 1.5, 1.5])
    many_labels = np.full_like(labels, -20.0)
    many_masks = np.full_like(masks, -5.0)
    for index in range(count):
        many_labels[0, index, 1] = 5.0 - index * 0.05
        half = slice(None, MASK_SIZE // 2) if index % 2 == 0 else slice(MASK_SIZE // 2, None)
        many_masks[half, :, index] = 5.0

    empty = segmenter.decode(dets, crowded, masks, 160, 90)
    many = segmenter.decode(oversized, many_labels, many_masks, 120, 80)

    assert empty.masks.shape == (0, 90, 160)
    assert len(many.scores) == count
    np.testing.assert_array_equal(many.boxes[0], [0.0, 0.0, 120.0, 80.0])
    assert many.masks[0, :40].all() and not many.masks[0, 40:].any()
    assert not many.masks[count - 1, :40].any() and many.masks[count - 1, 40:].all()


def test_package_rejects_components_from_different_builds(load_script, tmp_path) -> None:
    pytest.importorskip("cv2")
    segmenter = getattr(load_script("inference"), CLASS)
    with pytest.raises(ValueError, match="different builds"):
        segmenter._find_mpks(write_package(tmp_path / "package", MPKS[0], OTHER_DECODER))


def test_detection_limit_does_not_change_decoder_proposals(load_script, runtime, outputs, package) -> None:
    outputs[1][0, 0, 90] = -6.0

    with getattr(load_script("inference"), CLASS)(package, top_k=1) as model:
        result = model.infer(np.zeros((100, 200, 3), dtype=np.uint8))

    assert len(result.scores) == 1
    assert runtime.Tensor.from_numpy.call_args.args[0].shape == (1, QUERIES, 4)


def test_cli_segments_a_large_image(load_script, runtime, package, capsys) -> None:
    cv2 = pytest.importorskip("cv2")
    image_path = package.parent / "frame.png"
    image = _photo(800, 1400)
    assert cv2.imwrite(str(image_path), image[..., ::-1])

    assert load_script("inference").main(["--model-package-dir", str(package), "--input", str(image_path)]) == 0

    options = runtime.Model.call_args_list[0].args[1].preprocess
    segmenter = getattr(load_script("inference"), CLASS)
    expected_max_w = min(1400, segmenter.MAX_ANTIALIASED_WIDTH)
    assert (options.input_max_width, options.input_max_height) == (expected_max_w, 800)
    if 1400 > segmenter.MAX_ANTIALIASED_WIDTH:
        assert runtime.Tensor.from_numpy.call_args_list[0].args[0].shape == (800, 700, 3)
    else:
        np.testing.assert_array_equal(runtime.Tensor.from_numpy.call_args_list[0].args[0], image)
    out = capsys.readouterr().out
    assert "class=18 score=0.982 box=[350.0, 0.0, 1050.0, 400.0] mask_pixels=560000" in out


def test_an_image_over_neats_limit_shrinks_and_keeps_its_own_pixels_in_the_result(load_script, runtime, package):
    segmenter = getattr(load_script("inference"), CLASS)

    with segmenter(package, top_k=1, max_frame_width=5000, max_frame_height=40) as model:
        result = model.infer(np.zeros((40, 5000, 3), np.uint8))

    options = runtime.Model.call_args_list[0].args[1].preprocess
    assert (options.input_max_width, options.input_max_height) == (segmenter.MAX_ANTIALIASED_WIDTH, 40)
    factor_w = (5000 + segmenter.MAX_ANTIALIASED_WIDTH - 1) // segmenter.MAX_ANTIALIASED_WIDTH
    assert runtime.Tensor.from_numpy.call_args_list[0].args[0].shape == (40, 5000 // factor_w, 3)
    assert result.masks.shape == (1, 40, 5000)
    np.testing.assert_allclose(result.boxes, [[1250.0, 0.0, 3750.0, 20.0]])


def test_frame_tensor_clamps_width_above_4x_image_size_only(load_script, runtime, package) -> None:
    segmenter = getattr(load_script("inference"), CLASS)
    wide = segmenter.MAX_ANTIALIASED_WIDTH + 32

    with segmenter(package, max_frame_width=wide, max_frame_height=720) as model:
        model.frame_tensor(np.zeros((480, 640, 3), np.uint8))
        small_shape = runtime.Tensor.from_numpy.call_args.args[0].shape
        model.frame_tensor(np.zeros((720, wide, 3), np.uint8))
        wide_shape = runtime.Tensor.from_numpy.call_args.args[0].shape

    assert small_shape == (480, 640, 3)
    assert wide_shape == (720, wide // 2, 3)


def test_frame_tensor_rejects_oversized_frame_before_downsampling(load_script, runtime, package) -> None:
    segmenter = getattr(load_script("inference"), CLASS)

    with segmenter(package) as model:
        with pytest.raises(ValueError, match="exceeds the configured 1280x720"):
            model.infer(np.zeros((720, 1920, 3), np.uint8))


def test_decode_deduplicates_queries_before_resizing_masks(
    load_script, monkeypatch: pytest.MonkeyPatch, outputs
) -> None:
    cv2 = pytest.importorskip("cv2")
    segmenter = getattr(load_script("inference"), CLASS)
    dets, labels, masks = outputs
    # QUERY wins three distinct valid classes and QUERY+1 wins two: 5 detections across only 2 unique queries.
    dup_labels = np.full_like(labels, -20.0)
    dup_labels[0, QUERY, [1, 2, 3]] = [5.0, 4.5, 4.0]
    dup_labels[0, QUERY + 1, [4, 5]] = [4.8, 3.5]
    dup_masks = np.full_like(masks, -5.0)
    dup_masks[: MASK_SIZE // 2, :, QUERY] = 5.0
    dup_masks[MASK_SIZE // 2 :, :, QUERY + 1] = 5.0

    resized_channels: list[int] = []
    real_resize = cv2.resize

    def spy_resize(src: np.ndarray, dsize: tuple[int, int], **kwargs: Any) -> np.ndarray:
        resized_channels.append(src.shape[2] if src.ndim == 3 else 1)
        return real_resize(src, dsize, **kwargs)

    monkeypatch.setattr(cv2, "resize", spy_resize)
    result = segmenter.decode(dets, dup_labels, dup_masks, 160, 80, top_k=5, score_threshold=0.001)

    assert sum(resized_channels) == 2
    assert list(result.category_ids) == [1, 4, 2, 3, 5]
    for index, category in enumerate(result.category_ids):
        if category in (1, 2, 3):
            assert result.masks[index, :40].all() and not result.masks[index, 40:].any()
        else:
            assert not result.masks[index, :40].any() and result.masks[index, 40:].all()


def test_image_readers_ignore_exif_rotation(load_script, tmp_path) -> None:
    pytest.importorskip("cv2")
    pil_image = pytest.importorskip("PIL.Image")
    path = tmp_path / "rotated.jpg"
    exif = pil_image.Exif()
    exif[274] = 6  # Display rotated 90 degrees clockwise. COCO uses the stored dimensions.
    pil_image.new("RGB", (93, 42), (190, 50, 10)).save(path, exif=exif)

    rgb = load_script("inference")._read_rgb(path)
    scored = load_script("accuracy").read_rgb(path, {"width": 93, "height": 42})

    assert rgb.shape == scored.shape == (42, 93, 3)
    # OpenCV and Pillow can round a decoded JPEG differently.
    np.testing.assert_allclose(rgb[0, 0], [190, 50, 10], atol=2)
    np.testing.assert_allclose(scored[0, 0], [190, 50, 10], atol=2)


def test_each_iou_type_scores_results_without_the_other_field(load_script) -> None:
    accuracy = load_script("accuracy")
    detection = {"image_id": 7, "category_id": CATEGORY, "bbox": [0.0, 0.0, 4.0, 4.0], "score": 0.9}
    detection["segmentation"] = {"size": [8, 8], "counts": "mask"}

    masks = accuracy.coco_results([detection], "segm")
    boxes = accuracy.coco_results([detection], "bbox")

    # With a box present, COCO would take a mask's area from the box.
    assert [set(result) for result in masks] == [{"image_id", "category_id", "score", "segmentation"}]
    assert [set(result) for result in boxes] == [{"image_id", "category_id", "score", "bbox"}]
    assert {"bbox", "segmentation"} <= detection.keys()


class FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def to_numpy(self, copy: bool = True) -> np.ndarray:
        return self.array.copy() if copy else self.array

    def cvu(self) -> FakeTensor:
        return FakeTensor(self.array)


def fake_backbone(inputs: list[FakeTensor]) -> list[FakeTensor]:
    """Features and proposals that depend on the image's pixels and geometry."""
    image = inputs[0].array
    rng = np.random.default_rng([int(image.sum()), *image.shape])
    scores = rng.normal(size=(1, PROPOSALS)).astype(np.float32)
    boxes = rng.uniform(0.1, 0.9, size=(1, PROPOSALS, 4)).astype(np.float32)
    return [FakeTensor(np.float32([image.mean() / 100])), FakeTensor(scores), FakeTensor(boxes)]


def fake_decoder(inputs: list[FakeTensor]) -> list[FakeTensor]:
    """Boxes, logits and mask logits that depend on the features and the proposals the CPU selected."""
    features, proposals = (tensor.array for tensor in inputs)
    rng = np.random.default_rng(proposals.view(np.uint32).ravel())
    labels = (rng.normal(-5, 3, size=(1, QUERIES, 91)) + features[0]).astype(np.float32)
    masks = rng.normal(size=(1, MASK_SIZE, MASK_SIZE, QUERIES)).astype(np.float32)
    return [FakeTensor(proposals.copy()), FakeTensor(labels), FakeTensor(masks)]


class FakeRunner:
    """A queued runner that computes each result from its inputs only when pulled, so the caller must keep them."""

    def __init__(self, compute: Callable) -> None:
        self.compute = compute
        self.queue: deque[list[weakref.ref]] = deque()

    def run(self, inputs: list[FakeTensor], timeout_ms: int) -> list[FakeTensor]:
        return self.compute(inputs)

    def push(self, inputs: list[FakeTensor]) -> bool:
        self.queue.append([weakref.ref(tensor) for tensor in inputs])
        return True

    def pull(self, timeout_ms: int) -> SimpleNamespace | None:
        if not self.queue:
            return None
        inputs = [ref() for ref in self.queue.popleft()]
        assert None not in inputs, "an input was released before its result"
        return SimpleNamespace(tensors=self.compute(inputs))

    def close_input(self) -> None:
        pass

    def close(self) -> None:
        pass


@pytest.fixture
def queued(load_script, monkeypatch: pytest.MonkeyPatch):
    """accuracy.py with fake PyNeat tensors and input-dependent runners."""
    pyneat = MagicMock()
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    pyneat.Tensor.from_numpy.side_effect = lambda array, **_: FakeTensor(np.array(array))
    accuracy = load_script("accuracy")
    _encode_masks_in_threads(accuracy, monkeypatch)
    compute = {"backbone": fake_backbone, "decoder": fake_decoder}

    def model(path: str, *_: object) -> MagicMock:
        name = path.removesuffix("_mpk.tar.gz").rpartition("_")[2]
        return MagicMock(build=MagicMock(side_effect=lambda *args, **kwargs: FakeRunner(compute[name])))

    pyneat.Model.side_effect = model
    return accuracy


# Mixed portrait, landscape and square images.
SHAPES = [(48, 64), (64, 48), (30, 90), (90, 30), (40, 40), (55, 70), (70, 55), (33, 77), (77, 33)]


def write_images(directory: Path, count: int) -> list[dict]:
    pil_image = pytest.importorskip("PIL.Image")
    pytest.importorskip("cv2")
    directory.mkdir()
    rng = np.random.default_rng(0)
    records = []
    for index in range(count):
        height, width = SHAPES[index % len(SHAPES)]
        name = f"{index}.png"
        pil_image.fromarray(rng.integers(0, 256, (height, width, 3), np.uint8)).save(directory / name)
        records.append({"id": 100 + index, "file_name": name, "width": width, "height": height})
    return records


def test_queued_predictions_match_infer_in_dataset_order(load_script, queued, package, tmp_path) -> None:
    accuracy = queued
    segmenter = getattr(load_script("inference"), CLASS)
    image_dir = tmp_path / "val2017"
    # Past the prefetch window and the mask decoders' backlog, ending with a partial queue.
    records = write_images(image_dir, 17)

    with segmenter(package) as model:
        detections, _ = accuracy.predict(model, image_dir, records)
    expected = []
    with segmenter(package) as model:
        for record in records:
            image = accuracy.read_rgb(image_dir / record["file_name"], record)
            expected.extend(accuracy.coco_detections(model.infer(image), record["id"]))

    assert len(detections) == len(expected)
    for actual, wanted in zip(detections, expected, strict=True):
        np.testing.assert_array_equal(actual.pop("segmentation")["mask"], wanted.pop("segmentation")["mask"])
        assert actual == wanted


def test_baseline_feeds_the_class_proposals_from_the_backbone_to_the_decoder(load_script, outputs) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    baseline = load_script("baseline_accuracy")
    segmenter, surgery = getattr(baseline, CLASS), baseline.surgery
    dets, labels, masks = outputs
    rng = np.random.default_rng(0)
    features = rng.random((1, 8, 4, 4), dtype=np.float32)
    scores = rng.random((1, segmenter.QUERY_COUNT + 10), dtype=np.float32)
    boxes = rng.random((1, segmenter.QUERY_COUNT + 10, 4), dtype=np.float32)
    feeds = {}

    def session(name: str, results: list[np.ndarray]) -> SimpleNamespace:
        def run(outputs: list[str], inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            feeds[name] = (outputs, inputs)
            return results

        return SimpleNamespace(run=run)

    backbone = session("backbone", [features, scores, boxes])
    decoder = session("decoder", [dets, labels, masks.transpose(2, 0, 1)[None]])
    image = rng.random((1, 3, segmenter.IMAGE_SIZE, segmenter.IMAGE_SIZE), dtype=np.float32)

    result = baseline.run_graphs(backbone, decoder, image)

    assert feeds["backbone"][0] == [surgery.FEATURES, surgery.SCORES, surgery.BOXES]
    np.testing.assert_array_equal(feeds["backbone"][1][surgery.INPUT], image)
    assert feeds["decoder"][0] == surgery.OUTPUTS
    np.testing.assert_array_equal(feeds["decoder"][1][surgery.FEATURES], features)
    proposals = segmenter.select_top_proposals(scores, boxes)
    np.testing.assert_array_equal(feeds["decoder"][1][surgery.PROPOSALS], proposals)
    for actual, expected in zip(result, (dets, labels, masks), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
