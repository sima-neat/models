from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

NAMES = ("cat", "dog", "bus")
FEATURES = 4
GRIDS = (80, 40, 20)


def test_performance_meets_expected(performance, model_dir: Path, build_profile):
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []
    assert performance["metrics"]["throughput_fps"] > 0
    assert list(performance["components"]) == ["model"]
    model = performance["components"]["model"]
    assert model["mla_layer_stats"]["status"] == "ok"
    assert model["mla_stage_stats"]["status"] == "ok"
    # The vocabulary, NMS and masks run on the CPU after the graph, so the report must say Core does not time them.
    assert "Not timed:" in performance["workload"] and "vocabulary" in performance["workload"]


def _model_class(load_script, model_dir: Path) -> type:
    """inference.py's model class, named after the model folder; its decode needs no package."""
    pytest.importorskip("cv2")
    # Imported here: the DevKit collects this module with only the stage tests selected.
    from tests.test_inference_scripts import class_name_for

    return getattr(load_script("inference"), class_name_for(model_dir.name))


def _vocabulary(model: type, tmp_path: Path, names=NAMES, features=FEATURES) -> object:
    """A vocabulary whose layer at strides 8 and 16 scores name i by class feature channel i."""
    path = tmp_path / "vocabulary.npz"
    weight = np.eye(features, len(names), dtype=np.float32)
    bias = np.zeros(len(names), np.float32)
    np.savez(path, names=np.array(names), weight_0=weight, bias_0=bias, weight_1=weight, bias_1=bias)
    return model.load_vocabulary(path)


def _heads(names=NAMES, features=FEATURES) -> dict[str, np.ndarray]:
    """Channels-last heads with nothing proposed and nothing scored at stride 32, and prototypes whose first channel
    is 1 everywhere, so a cell with a mask coefficient of 5 masks its whole box."""
    heads = {}
    for level, grid in enumerate(GRIDS):
        heads[f"bbox_{level}"] = np.ones((grid, grid, 4), np.float32)
        heads[f"mask_coeff_{level}"] = np.zeros((grid, grid, 32), np.float32)
        if level < 2:
            heads[f"proposal_logit_{level}"] = np.full((grid, grid, 1), -20, np.float32)
            heads[f"class_feature_{level}"] = np.full((grid, grid, features), 9, np.float32)
    heads["class_logit_2"] = np.full((20, 20, len(names)), -20, np.float32)
    heads["mask_proto"] = np.zeros((160, 160, 32), np.float32)
    heads["mask_proto"][..., 0] = 1
    return heads


# A 640x640 image fills the letterbox, so its boxes are letterbox boxes.
SQUARE = (1.0, 0, 0, 640, 640)


def test_frame_without_proposals_decodes_empty(load_script, model_dir, tmp_path) -> None:
    """Every proposal of strides 8 and 16 below its threshold, and every stride-32 logit below the score threshold:
    no detection, however high the class features would score, and no error."""
    model = _model_class(load_script, model_dir)

    segmentations = model.decode_prompt_free(_heads(), _vocabulary(model, tmp_path), SQUARE)

    assert segmentations.boxes.shape == (0, 6) and segmentations.boxes.dtype == np.float32
    assert segmentations.masks == ()


def test_decode_scores_the_vocabulary_only_where_a_proposal_passes(load_script, model_dir, tmp_path) -> None:
    """At stride 8 a cell whose proposal passes is scored by the vocabulary layer and one whose proposal fails is not;
    at stride 32 every cell's logits count. Each detection names its best name, best score first."""
    model = _model_class(load_script, model_dir)
    heads = _heads()
    heads["class_feature_0"][:] = 0
    heads["proposal_logit_0"][10, 20] = 0
    heads["class_feature_0"][10, 20, 1] = 6
    heads["mask_coeff_0"][10, 20, 0] = 5
    # A cell that would name "cat" with the highest score, if its proposal passed.
    heads["class_feature_0"][30, 40, 0] = 8
    heads["mask_coeff_0"][30, 40, 0] = 5
    heads["class_logit_2"][5, 5, 2] = 3
    heads["mask_coeff_2"][5, 5, 0] = 5

    boxes = model.decode_prompt_free(heads, _vocabulary(model, tmp_path), SQUARE).boxes

    # dog at stride 8: cell center (20.5, 10.5) cells, one cell to each edge; bus at stride 32 around (5.5, 5.5).
    np.testing.assert_array_equal(boxes[:, :4], [[156, 76, 172, 92], [144, 144, 208, 208]])
    np.testing.assert_allclose(boxes[:, 4], 1 / (1 + np.exp([-6.0, -3.0])), rtol=1e-6)
    assert boxes[:, 5].tolist() == [1, 2]


@pytest.mark.parametrize(("distance", "kept"), [(1, [1, 2]), (2, [1])])
def test_decode_suppresses_overlaps_across_names_above_iou_half(load_script, model_dir, tmp_path, distance, kept):
    """As YOLOE's predict, NMS ignores the name: two neighbors overlapping at IoU 0.6 keep the better one, and at IoU
    1/3 both stay."""
    model = _model_class(load_script, model_dir)
    heads = _heads()
    heads["bbox_2"][:] = distance
    heads["class_logit_2"][5, 5, 1] = 4
    heads["class_logit_2"][5, 6, 2] = 3
    heads["mask_coeff_2"][5, 5:7, 0] = 5

    boxes = model.decode_prompt_free(heads, _vocabulary(model, tmp_path), SQUARE).boxes

    assert boxes[:, 5].tolist() == kept


@pytest.mark.filterwarnings("error")
def test_boxes_without_area_decode_without_an_undefined_overlap(load_script, model_dir, tmp_path) -> None:
    """Two cells whose boxes have no area overlap at IoU 0, not at an undefined 0 / 0, and then hold no mask pixel."""
    model = _model_class(load_script, model_dir)
    heads = _heads()
    heads["bbox_2"][5, 5:7] = 0
    heads["class_logit_2"][5, 5, 1] = 4
    heads["class_logit_2"][5, 6, 2] = 3
    heads["mask_coeff_2"][5, 5:7, 0] = 5

    segmentations = model.decode_prompt_free(heads, _vocabulary(model, tmp_path), SQUARE)

    assert segmentations.boxes.shape == (0, 6) and segmentations.masks == ()


@pytest.mark.parametrize("distances", [[-1, 1, -1, 1], [1, -1, 1, -1]], ids=["x2 < x1", "y2 < y1"])
def test_inverted_box_decodes_to_no_detection(load_script, model_dir, tmp_path, distances) -> None:
    """A cell whose left and right (or top and bottom) distances sum below zero has x2 < x1 (or y2 < y1). Ultralytics'
    crop keeps no pixel of it, so its mask is empty and the detection is dropped, without an error, beside a regular
    detection."""
    model = _model_class(load_script, model_dir)
    heads = _heads()
    heads["bbox_2"][5, 5] = distances
    heads["class_logit_2"][5, 5, 1] = 4
    heads["class_logit_2"][10, 10, 2] = 3
    heads["mask_coeff_2"][[5, 10], [5, 10], 0] = 5

    boxes = model.decode_prompt_free(heads, _vocabulary(model, tmp_path), SQUARE).boxes

    assert boxes[:, 5].tolist() == [2]


def test_decode_keeps_the_best_top_k_boxes(load_script, model_dir, tmp_path) -> None:
    """With 400 separate stride-32 cells above the score threshold, the decode keeps the 300 best."""
    model = _model_class(load_script, model_dir)
    heads = _heads()
    # One cell's own box: half a cell to each edge, so no two boxes overlap. Scores rise with the cell index.
    heads["bbox_2"][:] = 0.5
    heads["class_logit_2"][:, :, 0] = np.linspace(0, 4, 400).reshape(20, 20)
    heads["mask_coeff_2"][..., 0] = 5

    boxes = model.decode_prompt_free(heads, _vocabulary(model, tmp_path), SQUARE).boxes

    assert len(boxes) == model.TOP_K == 300
    expected = 1 / (1 + np.exp(-np.linspace(0, 4, 400)[::-1][:300]))
    np.testing.assert_allclose(boxes[:, 4], expected, rtol=1e-6)


def test_detections_without_mask_pixels_are_dropped(load_script, model_dir, tmp_path) -> None:
    """As YOLOE's predict, only detections whose mask holds a pixel are returned."""
    model = _model_class(load_script, model_dir)
    heads = _heads()
    heads["class_logit_2"][5, 5, 1] = 4
    heads["class_logit_2"][10, 10, 2] = 3
    heads["mask_coeff_2"][10, 10, 0] = 5

    segmentations = model.decode_prompt_free(heads, _vocabulary(model, tmp_path), SQUARE)

    assert segmentations.boxes[:, 5].tolist() == [2]
    (mask,) = segmentations.masks
    assert mask.shape == (64, 64) and mask.all()


def test_decode_rejects_a_vocabulary_of_another_graph(load_script, model_dir, tmp_path) -> None:
    model = _model_class(load_script, model_dir)
    vocabulary = _vocabulary(model, tmp_path)

    with pytest.raises(ValueError, match="vocabulary"):
        model.decode_prompt_free(_heads(names=(*NAMES, "zoo")), vocabulary, SQUARE)
    with pytest.raises(ValueError, match="vocabulary"):
        model.decode_prompt_free(_heads(features=FEATURES + 1), vocabulary, SQUARE)


def test_vocabulary_file_must_hold_one_layer_per_proposal_level(load_script, model_dir, tmp_path) -> None:
    model = _model_class(load_script, model_dir)
    path = tmp_path / "vocabulary.npz"
    weight, bias = np.eye(FEATURES, 3, dtype=np.float32), np.zeros(3, np.float32)
    np.savez(path, names=np.array(NAMES), weight_0=weight, bias_0=bias, weight_1=weight[:, :2], bias_1=bias)

    with pytest.raises(ValueError, match="vocabulary"):
        model.load_vocabulary(path)


def _geometry(load_script, width: int, height: int) -> tuple[float, int, int, int, int]:
    """The letterbox geometry the class's prepare_image returns for an image of this size."""
    gain, _, (left, top, _, _) = load_script("calibration").letterbox_geometry(width, height)
    return gain, left, top, width, height


def test_resize_sources_follow_torch_bilinear_without_corner_alignment(load_script, model_dir) -> None:
    """Each image pixel samples the 160x160 mask at its center's position in the letterbox, as a bilinear resize
    without corner alignment does, so a linear ramp crosses half probability at the image position it encodes."""
    # A 1280x720 image fills 640x360 letterbox pixels below 140 rows of padding, so one mask cell spans 8 image pixels.
    width, height = 1280, 720
    geometry = _geometry(load_script, width, height)
    assert geometry == (0.5, 0, 140, width, height)
    columns, rows = np.meshgrid(np.arange(160) + 0.5, np.arange(160) + 0.5)
    # Half probability falls on image column 400 in the first mask and on image row 200 in the second.
    ramps = np.stack([127.5 + 8 * (columns - 400 / 8), 127.5 + 8 * (rows - (200 / 2 + 140) / 4)])
    ramps = ramps.clip(0, 255).astype(np.uint8)
    boxes = np.array([[300, 100, 500, 110, 0.9, 0], [10, 150, 20, 250, 0.8, 0]], np.float32)

    first, second = _model_class(load_script, model_dir).restore_masks(boxes, ramps, geometry)

    assert (first.shape, second.shape) == ((10, 200), (100, 10))
    assert {first.dtype, second.dtype} == {np.dtype(bool)}
    # Columns 400 to 499 of the box's 300 to 499, and rows 200 to 249 of its 150 to 249.
    np.testing.assert_allclose(first.sum(axis=1), 100, atol=1)
    assert first[:, -1].all() and not first[:, 0].any()
    np.testing.assert_allclose(second.sum(axis=0), 50, atol=1)


@pytest.mark.parametrize(("width", "height"), [(1280, 720), (333, 100), (100, 333), (640, 640)])
def test_a_positive_mask_over_the_whole_frame_sets_every_image_pixel(load_script, model_dir, width, height) -> None:
    """A box over the whole image with a mask of 255 everywhere gives a mask of the image's size with every pixel set;
    an empty box gives an empty mask."""
    boxes = np.array([[0, 0, width, height, 0.9, 0], [9, 5, 9, 8, 0.5, 0]], np.float32)
    masks = np.full((2, 160, 160), 255, np.uint8)

    whole, empty = _model_class(load_script, model_dir).restore_masks(
        boxes, masks, _geometry(load_script, width, height)
    )

    assert whole.shape == (height, width) and whole.all()
    assert empty.shape == (3, 0)


# The third box's corners in image pixels: (320, 320, 330.3, 330.7) on the letterbox, undone and rounded up. At
# 1280x720 its far corner lies at (660.6, 381.4), which rounds up to (661, 382) and to the nearest pixel to (661, 381).
INNER_BOXES = {
    (1280, 720): [640, 360, 661, 382],
    (720, 1280): [360, 640, 381, 662],
    (100, 60): [50, 30, 52, 32],
    (333, 100): [167, 50, 172, 56],
}


@pytest.mark.parametrize(("width", "height"), list(INNER_BOXES))
def test_image_boxes_invert_the_letterbox_round_and_clip(load_script, model_dir, width, height) -> None:
    """A box on the letterbox border maps to the image edges, one over the padding is clipped to the image, and every
    corner rounds up to a whole image pixel, the first one Ultralytics' mask crop leaves out."""
    calibration = load_script("calibration")
    _, _, (left, top, right, bottom) = calibration.letterbox_geometry(width, height)
    letterbox = np.array(
        [[left, top, 640 - right, 640 - bottom, 0.9, 0], [0, 0, 640, 640, 0.8, 1], [320, 320, 330.3, 330.7, 0.7, 0]],
        np.float32,
    )

    boxes = _model_class(load_script, model_dir).source_boxes(letterbox, _geometry(load_script, width, height))

    np.testing.assert_array_equal(boxes[0, :4], [0, 0, width, height])
    np.testing.assert_array_equal(boxes[1, :4], [0, 0, width, height])
    np.testing.assert_array_equal(boxes[2, :4], INNER_BOXES[width, height])
    assert boxes.dtype == np.float32


@pytest.mark.parametrize(("height", "width"), [(480, 640), (333, 100)])
def test_prepared_image_matches_calibration(load_script, model_dir, height, width) -> None:
    cv2 = pytest.importorskip("cv2")
    calibration = load_script("calibration")
    rng = np.random.default_rng(height * width)
    rgb = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    ok, png = cv2.imencode(".png", rgb[:, :, ::-1])
    assert ok

    prepared, letterbox = _model_class(load_script, model_dir).prepare_image(rgb)

    np.testing.assert_array_equal(prepared, calibration.preprocess_image(png.tobytes()), strict=True)
    gain, _, (left, top, _, _) = calibration.letterbox_geometry(width, height)
    assert letterbox == (gain, left, top, width, height)


class _Saved(SimpleNamespace):
    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(vars(self)), encoding="utf-8")


class _Output:
    """A PyNeat output tensor: the head, channels-last with its batch axis, as the DevKit returns it."""

    def __init__(self, value: np.ndarray) -> None:
        self.value = value

    def to_numpy(self, *, copy: bool) -> np.ndarray:
        return self.value[None].copy()


@pytest.fixture
def package(model_dir: Path, tmp_path: Path) -> Path:
    """An extracted package: the MPK and the vocabulary in model/, as compile-outputs.json lists it."""
    root = tmp_path / "package"
    (root / "model").mkdir(parents=True)
    (root / f"{model_dir.name}_w16a16_mpk.tar.gz").write_bytes(b"mpk")
    weight = np.eye(FEATURES, len(NAMES), dtype=np.float32)
    bias = np.zeros(len(NAMES), np.float32)
    np.savez(
        root / "model/vocabulary.npz", names=np.array(NAMES), weight_0=weight, bias_0=bias, weight_1=weight, bias_1=bias
    )
    return root


def _pyneat(monkeypatch, outputs, events, benchmarks, fail=False) -> MagicMock:
    """PyNeat with a model whose runner returns these heads, in the graph's output order."""
    fixture = Path(__file__).resolve().parents[4] / "tests/fixtures/core-benchmark-report.json"
    core_report = json.loads(fixture.read_text(encoding="utf-8"))
    pyneat = MagicMock(__version__="0.6.2", BenchmarkOptions=SimpleNamespace, BenchmarkReport=_Saved)
    pyneat.build_info.return_value = {}
    pyneat.Tensor.from_numpy.side_effect = lambda value, **kwargs: value

    def run(tensors, timeout_ms):
        events.append("run")
        if fail:
            raise TimeoutError("model timed out")
        return [_Output(value) for value in outputs]

    def benchmark(options):
        events.append("benchmark")
        benchmarks.append(options)
        return _Saved(**core_report)

    model = MagicMock()
    model.build.return_value.run.side_effect = run
    model.build.return_value.close.side_effect = lambda: events.append("close")
    model.benchmark.side_effect = benchmark
    model.execution_plan.return_value.to_json.return_value = json.dumps({"model": "model"})
    pyneat.Model.return_value = model
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    return pyneat


def _bus_heads(model: type) -> list[np.ndarray]:
    """Heads naming one bus at stride 32, in the graph's output order."""
    heads = _heads()
    heads["class_logit_2"][5, 5, 2] = 3
    heads["mask_coeff_2"][5, 5, 0] = 5
    return [heads[name] for name in model.OUTPUTS]


def test_heads_name_each_output_by_its_shape(load_script, model_dir, tmp_path) -> None:
    """In MPK order, each output becomes its named head without the batch axis."""
    model = _model_class(load_script, model_dir)
    outputs = _bus_heads(model)

    heads = model.heads([_Output(value) for value in outputs], _vocabulary(model, tmp_path))

    assert list(heads) == list(model.OUTPUTS)
    for name, value in zip(model.OUTPUTS, outputs, strict=True):
        np.testing.assert_array_equal(heads[name], value)


@pytest.mark.parametrize(
    ("first", "second"),
    [("bbox_2", "proposal_logit_1"), ("class_feature_0", "class_feature_1"), ("class_logit_2", "mask_coeff_2")],
)
def test_heads_reject_outputs_out_of_order(load_script, model_dir, tmp_path, first, second) -> None:
    """Two outputs swapped in the MPK order fail the shape check at the first of them, also bbox_2 and
    proposal_logit_1, which hold the same 1600 values."""
    model = _model_class(load_script, model_dir)
    outputs = dict(zip(model.OUTPUTS, _bus_heads(model), strict=True))
    outputs[first], outputs[second] = outputs[second], outputs[first]

    with pytest.raises(RuntimeError, match=f"expected {first} as "):
        model.heads([_Output(value) for value in outputs.values()], _vocabulary(model, tmp_path))


def test_cli_prints_named_detections(load_script, model_dir, package, tmp_path, monkeypatch, capsys) -> None:
    cv2 = pytest.importorskip("cv2")
    events = []
    _pyneat(monkeypatch, [], events, [])
    model = _model_class(load_script, model_dir)
    sys.modules["pyneat"].Model.return_value.build.return_value.run.side_effect = lambda tensors, timeout_ms: [
        _Output(value) for value in _bus_heads(model)
    ]
    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), np.full((640, 640, 3), 90, np.uint8))

    assert load_script("inference").main(["--model-package-dir", str(package), "--input", str(image)]) == 0

    assert capsys.readouterr().out == "name=bus score=0.953 box=[144.0, 144.0, 208.0, 208.0] mask_pixels=4096\n"


@pytest.mark.parametrize("prediction", ["passes", "times_out"])
def test_core_benchmarks_the_model_on_the_checked_frame(
    load_script, model_dir, package, tmp_path, monkeypatch, prediction
):
    """The class decodes one prediction of the fixed frame first, then Core times the model on the same tensor. A
    failed prediction prevents any timing."""
    events, benchmarks = [], []
    _pyneat(monkeypatch, [], events, benchmarks, fail=prediction == "times_out")
    model = _model_class(load_script, model_dir)
    sys.modules["pyneat"].Model.return_value.build.return_value.run.side_effect = (
        (lambda tensors, timeout_ms: events.append("run") or [_Output(value) for value in _bus_heads(model)])
        if prediction == "passes"
        else TimeoutError("model timed out")
    )
    performance = load_script("performance")
    arguments = ["--mpk", str(next(package.glob("*_mpk.tar.gz"))), "--output", str(tmp_path / "report")]

    if prediction == "times_out":
        with pytest.raises(TimeoutError):
            performance.main(arguments)
        assert not benchmarks and not (tmp_path / "report").exists()
        return

    performance.main(arguments)

    assert events == ["run", "close", "benchmark"]
    (options,) = benchmarks
    assert (options.num_samples, options.min_duration_ms) == (1_000, 60_000)
    assert options.include_mla_layer_stats and options.include_mla_stage_stats
    (timed,) = options.inputs
    frame = performance.fixed_frame()
    np.testing.assert_array_equal(timed, model.prepare_image(frame)[0][None])
    report = json.loads((tmp_path / "report/model-report.json").read_text(encoding="utf-8"))
    assert "1280x720 RGB frame" in report["workload"] and "Not timed:" in report["workload"]
    assert "vocabulary" in report["workload"] and "class-agnostic NMS 0.5" in report["workload"]
