from __future__ import annotations

import io
import json
import sys
import tarfile
from collections import deque
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

# The input shapes PyNeat reports for the compiled components, batch included.
TEXT_INPUTS = {"token_embeddings": (1, 1, 77, 512), "eos_selector": (1, 1, 77, 1)}
# Listed out of calling order too.
VISUAL_INPUTS = {"region_mask": (1, 80, 80, 1), "images": (1, 640, 640, 3)}
# Listed out of alphabetical and calling order, so a test sees the MPK order decide the tensor order.
DETECTOR_INPUTS = {"prompt_mask": (1, 80), "images": (1, 640, 640, 3), "text_embeddings": (1, 80, 512)}
END_OF_TEXT = 49407


def test_accuracy_meets_expected(accuracy, model_dir: Path, build_profile):
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    result = accuracy["datasets"]["coco-2017-val"]
    assert result["evaluated_samples"] == result["available_samples"] == 5000


class _Tokenizer:
    """CLIP-like IDs: start, one ID per word, end-of-text, padded with token 0 to 77 and never truncated."""

    def no_truncation(self) -> None:
        pass

    def enable_padding(self, **kwargs: Any) -> None:
        assert kwargs == {"length": 77, "pad_id": 0, "pad_token": "!"}

    def encode(self, name: str) -> SimpleNamespace:
        ids = [49406, *(_word_id(word) for word in name.split()), END_OF_TEXT]
        return SimpleNamespace(ids=ids + [0] * (77 - len(ids)))


def _word_id(word: str) -> int:
    return 1000 + sum(map(ord, word))


def _archive(path: Path, inputs: dict[str, tuple[int, ...]]) -> Path:
    manifest = json.dumps({"input_nodes": [{"name": name} for name in inputs]}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo("component/model_mpk.json")
        info.size = len(manifest)
        archive.addfile(info, io.BytesIO(manifest))
    return path


@pytest.fixture
def package(model_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """An extracted download: the three MPK archives under their package names, with prompt_assets beside them."""
    assets = tmp_path / "package/prompt_assets"
    assets.mkdir(parents=True)
    # Sparse on disk: the real loader reads a full-size table without 96 MiB of fixture values.
    table = np.lib.format.open_memmap(
        assets / "token_embedding_table.npy", mode="w+", dtype=np.float32, shape=(49408, 512)
    )
    # Column 0 holds each word token's ID, so a fake text encoder can tell which name it received.
    table[1000:3000, 0] = np.arange(1000, 3000)
    del table
    (assets / "tokenizer.json").write_text("{}")
    tokenizers = SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda path: _Tokenizer()))
    monkeypatch.setitem(sys.modules, "tokenizers", tokenizers)
    build = f"{model_dir.name}_w16a16_w8a8_mixed"
    return SimpleNamespace(
        root=tmp_path / "package",
        text_encoder=_archive(tmp_path / f"package/{build}_text_encoder_mpk.tar.gz", TEXT_INPUTS),
        visual_prompt_encoder=_archive(tmp_path / f"package/{build}_visual_prompt_encoder_mpk.tar.gz", VISUAL_INPUTS),
        detector=_archive(tmp_path / f"package/{build}_detector_mpk.tar.gz", DETECTOR_INPUTS),
    )


class _Output:
    def __init__(self, value: np.ndarray) -> None:
        self.value = value

    def to_numpy(self, *, copy: bool) -> np.ndarray:
        assert copy
        return self.value.copy()


@pytest.fixture
def pyneat(monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]) -> MagicMock:
    """PyNeat stand-in: the text encoder returns a one-hot vector per first word, the visual prompt encoder one at
    the number of marked cells; the detector returns the payload a test sets in `detections`, or, when it is None, one
    box per frame scored by the frame's center pixel."""
    module = MagicMock()
    module.detections = None
    # The latest model of each component, by component ID.
    module.components = {}
    module.Tensor.from_numpy.side_effect = lambda value, **kwargs: value

    def encode_text(tensors: list[np.ndarray], timeout_ms: int) -> list[_Output]:
        vector = np.zeros(512, np.float32)
        vector[int(tensors[0][0, 0, 1, 0]) % 512] = 1
        return [_Output(vector)]

    def decode_bbox(outputs: list[np.ndarray], *, strict: bool) -> list[_Output]:
        assert strict
        if module.detections is not None:
            return [_Output(module.detections)]
        image = outputs[list(DETECTOR_INPUTS).index("images")]
        return [_Output(np.array([[100, 200, 300, 400, image[0, 320, 320, 0], 0]], np.float32))]

    def encode_region(tensors: list[np.ndarray], timeout_ms: int) -> list[_Output]:
        vector = np.zeros(512, np.float32)
        vector[int(tensors[list(VISUAL_INPUTS).index("region_mask")].sum()) % 512] = 1
        return [_Output(vector)]

    module.decode_bbox.side_effect = decode_bbox

    def model(path: str, options: Any) -> MagicMock:
        component = MagicMock(options=options)
        role = next(role for role in ("text_encoder", "visual_prompt_encoder", "detector") if role in path)
        inputs = {"text_encoder": TEXT_INPUTS, "visual_prompt_encoder": VISUAL_INPUTS}.get(role, DETECTOR_INPUTS)
        component.input_specs.return_value = [SimpleNamespace(shape=shape) for shape in inputs.values()]
        module.components[role] = component
        runner = component.build.return_value
        if role == "text_encoder":
            runner.run.side_effect = encode_text
        elif role == "visual_prompt_encoder":
            runner.run.side_effect = encode_region
        else:
            runner.run.side_effect = lambda tensors, timeout_ms: tensors
            # A FIFO queue: pull returns the oldest pushed frame's outputs, or None like Core when none is left.
            runner.queue = deque()
            runner.push.side_effect = lambda tensors: runner.queue.append(tensors) or True
            runner.pull.side_effect = lambda timeout_ms: (
                SimpleNamespace(tensors=runner.queue.popleft()) if runner.queue else None
            )
        return component

    module.Model.side_effect = model
    monkeypatch.setitem(sys.modules, "pyneat", module)
    return module


@pytest.fixture
def inference(load_script: Callable[[str], ModuleType], pyneat: MagicMock, package: SimpleNamespace) -> ModuleType:
    return load_script("inference")


def _detector_class(inference: ModuleType, model_dir: Path) -> type:
    """The model class, named after the model folder, as tests/test_inference_scripts.py requires."""
    # Imported here: the DevKit collects this module with only the stage tests selected.
    from tests.test_inference_scripts import class_name_for

    return getattr(inference, class_name_for(model_dir.name))


def _frame(value: int, height: int = 480, width: int = 640) -> np.ndarray:
    return np.full((height, width, 3), value, np.uint8)


def test_detector_decodes_with_yolo26_class_wise_nms_at_validation_settings(inference, package, model_dir) -> None:
    with _detector_class(inference, model_dir)(package.root) as model:
        options = model.detector.options

    assert options.decode_type == inference.pyneat.BoxDecodeType.YoloV26
    assert (options.num_classes, options.top_k, options.score_threshold) == (80, 300, 0.001)
    # Ultralytics' COCO validation IoU; at 0 YOLO26's BoxDecode would skip NMS.
    assert options.nms_iou_threshold == 0.7
    assert (options.boxdecode_original_width, options.boxdecode_original_height) == (640, 640)


def test_encode_prompts_prepares_names_once_in_order(inference, package, model_dir) -> None:
    with _detector_class(inference, model_dir)(package.root) as model:
        prepared = model.encode_prompts(["dog", "person"])

    assert prepared.names == ("dog", "person")
    assert prepared.vectors.shape == (80, 512) and prepared.vectors.dtype == np.float32
    assert prepared.vectors[0, _word_id("dog") % 512] == prepared.vectors[1, _word_id("person") % 512] == 1
    assert not prepared.vectors[2:].any()
    np.testing.assert_array_equal(prepared.mask, [1, 1] + [0] * 78)
    tokens, selector = model.text_encoder.build.return_value.run.call_args.args[0]
    assert tokens.shape == (1, 1, 77, 512) and selector.shape == (1, 1, 77, 1)
    assert tokens[0, 0, 1, 0] == _word_id("person")
    # The end-of-text token of "person" is the third; the padding after it is token 0.
    assert np.flatnonzero(selector).tolist() == [2]


def test_encode_prompts_mixes_names_and_example_regions_in_slot_order(inference, package, model_dir) -> None:
    """Each example region runs the visual prompt encoder on its image's letterbox and region mask, in MPK input
    order, and its class embedding fills its slot as a name's does."""
    pytest.importorskip("cv2")
    model_class = _detector_class(inference, model_dir)
    # A 1280x720 frame: 640x360 in the letterbox, 140 rows below its top. Columns 10 to 29 and rows 18 to 32.
    example = inference.VisualPrompt("this dog", _frame(7, 720, 1280), (160, 0, 480, 240))

    with model_class(package.root) as model:
        prepared = model.encode_prompts(["person", example, "bus"])

    assert prepared.names == ("person", "this dog", "bus")
    np.testing.assert_array_equal(prepared.mask, [1, 1, 1] + [0] * 77)
    assert prepared.vectors[1, (20 * 15) % 512] == 1 and prepared.vectors[1].sum() == 1
    region, image = model.visual_prompt_encoder.build.return_value.run.call_args.args[0]
    assert (region.shape, image.shape) == ((1, 80, 80, 1), (1, 640, 640, 3))
    np.testing.assert_array_equal(region[0, :, :, 0], model_class.region_mask(np.array(example.box), (1280, 720))[0, 0])
    np.testing.assert_array_equal(image[0], model_class.prepare_image(example.image)[0])
    model.visual_prompt_encoder.build.return_value.close.assert_called_once()


@pytest.mark.parametrize(
    "example",
    [
        lambda inference, frame: inference.VisualPrompt("empty", frame, (10, 10, 10, 20)),
        lambda inference, frame: inference.VisualPrompt("gray", frame[:, :, 0], (0, 0, 9, 9)),
        lambda inference, frame: inference.VisualPrompt(" ", frame, (0, 0, 9, 9)),
    ],
    ids=["no-area", "not-rgb", "no-name"],
)
def test_invalid_example_regions_are_rejected_before_encoding(inference, package, model_dir, example) -> None:
    pytest.importorskip("cv2")
    with _detector_class(inference, model_dir)(package.root) as model:
        with pytest.raises(ValueError):
            model.encode_prompts(["dog", example(inference, _frame(3))])

    model.text_encoder.build.assert_not_called()
    model.visual_prompt_encoder.build.assert_not_called()


def test_long_prompt_is_rejected_with_the_limit(inference, package, model_dir) -> None:
    """A prompt of 78 tokens, one more than the context, fails before the text encoder runs."""
    # The start and end-of-text tokens and 76 words.
    longest = " ".join(["word"] * 75)
    too_long = " ".join(["word"] * 76)

    with _detector_class(inference, model_dir)(package.root) as model:
        assert model.text_inputs(longest)
        with pytest.raises(ValueError, match="78 tokens, more than the 77-token context"):
            model.text_inputs(too_long)
        model.text_encoder.build.reset_mock()
        with pytest.raises(ValueError, match="77-token context"):
            model.encode_prompts(["dog", too_long])

    model.text_encoder.build.assert_not_called()


@pytest.mark.parametrize(
    ("names", "error"),
    [([f"name {index}" for index in range(81)], "at most 80"), (["dog", "dog"], "distinct"), (["dog", " "], "empty")],
)
def test_invalid_names_are_rejected_before_encoding(inference, package, model_dir, names, error) -> None:
    with _detector_class(inference, model_dir)(package.root) as model:
        with pytest.raises(ValueError, match=error):
            model.encode_prompts(names)

    model.text_encoder.build.assert_not_called()


def test_no_prompts_skip_the_detector(inference, package, model_dir) -> None:
    pytest.importorskip("cv2")

    with _detector_class(inference, model_dir)(package.root) as model:
        prepared = model.encode_prompts([])
        boxes = model.infer(_frame(5), prepared)

    assert prepared.names == () and not prepared.mask.any()
    assert boxes.shape == (0, 6) and boxes.dtype == np.float32
    model.text_encoder.build.assert_not_called()
    model.visual_prompt_encoder.build.assert_not_called()
    model.detector.build.assert_not_called()


def test_unused_slots_never_detect(inference, package, pyneat, model_dir) -> None:
    """With three prompts, a row BoxDecode returns for slot 3 or 79 is dropped, and rows for slots 0-2 stay."""
    pytest.importorskip("cv2")
    pyneat.detections = np.array(
        [[0, 0, 64, 64, 0.9, 0], [0, 0, 64, 64, 0.8, 3], [0, 0, 64, 64, 0.7, 2], [0, 0, 64, 64, 0.6, 79]], np.float32
    )

    with _detector_class(inference, model_dir)(package.root) as model:
        boxes = model.infer(_frame(5, 640, 640), model.encode_prompts(["person", "bus", "shoe"]))

    np.testing.assert_array_equal(boxes[:, 5], [0, 2])


def test_baseline_decode_keeps_only_prompted_slots(load_script) -> None:
    """The host decode scores the graph's masked logit 0, below every threshold, so slots 3-79 never detect."""
    baseline = load_script("baseline_accuracy")
    surgery = load_script("surgery")
    rng = np.random.default_rng(0)
    boxes = [rng.uniform(0.5, 2, (1, 4, grid, grid)).astype(np.float32) for grid in surgery.GRIDS]
    logits = []
    for grid in surgery.GRIDS:
        level = np.full((1, 80, grid, grid), surgery.MASKED_LOGIT, np.float32)
        level[0, :3] = rng.normal(-4, 2, (3, grid, grid))
        logits.append(level)
    detector = SimpleNamespace(run=lambda outputs, feed: [*boxes, *logits])
    image = np.zeros((1, 3, 640, 640), np.float32)

    rows = baseline.detect(detector, {}, image, 640, 640)

    assert len(rows) and set(rows[:, 5].astype(int)) <= {0, 1, 2}


@pytest.mark.parametrize(("width", "height"), [(1280, 720), (720, 1280), (100, 60)])
def test_image_boxes_invert_the_letterbox_and_clip(
    load_script, inference, package, pyneat, model_dir, width, height
) -> None:
    """A box on the letterbox border maps to the image edges, and one over the padding is clipped to the image."""
    pytest.importorskip("cv2")
    calibration = load_script("calibration")
    _, _, (left, top, right, bottom) = calibration.letterbox_geometry(width, height)
    pyneat.detections = np.array(
        [[left, top, 640 - right, 640 - bottom, 0.9, 0], [0, 0, 640, 640, 0.8, 1], [320, 320, 330, 330, 0.7, 0]],
        np.float32,
    )

    with _detector_class(inference, model_dir)(package.root) as model:
        boxes = model.infer(_frame(9, height, width), model.encode_prompts(["person", "bus"]))

    np.testing.assert_allclose(boxes[0, :4], [0, 0, width, height], atol=1e-3)
    np.testing.assert_allclose(boxes[1, :4], [0, 0, width, height], atol=1e-3)
    assert ((boxes[:, [0, 2]] >= 0) & (boxes[:, [0, 2]] <= width)).all()
    assert ((boxes[:, [1, 3]] >= 0) & (boxes[:, [1, 3]] <= height)).all()
    assert boxes.dtype == np.float32


@pytest.mark.parametrize(("height", "width"), [(480, 640), (333, 100)])
def test_prepared_image_matches_calibration(load_script, model_dir, height, width) -> None:
    cv2 = pytest.importorskip("cv2")
    calibration = load_script("calibration")
    inference = load_script("inference")
    rng = np.random.default_rng(height * width)
    rgb = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    ok, png = cv2.imencode(".png", rgb[:, :, ::-1])
    assert ok

    prepared, letterbox = _detector_class(inference, model_dir).prepare_image(rgb)

    np.testing.assert_array_equal(prepared, calibration.preprocess_image(png.tobytes()), strict=True)
    gain, _, (left, top, _, _) = calibration.letterbox_geometry(width, height)
    assert letterbox == (gain, left, top, width, height)


def test_infer_sends_the_prepared_prompts_in_mpk_order(inference, package, pyneat, model_dir) -> None:
    pytest.importorskip("cv2")
    pyneat.detections = np.empty((0, 6), np.float32)

    with _detector_class(inference, model_dir)(package.root) as model:
        prepared = model.encode_prompts(["dog", "person"])
        empty = model.infer(_frame(5, 640, 320), prepared)

    assert empty.dtype == np.float32 and empty.shape == (0, 6)
    mask, image, vectors = model.detector.build.return_value.run.call_args.args[0]
    assert (mask.shape, image.shape, vectors.shape) == ((1, 80), (1, 640, 640, 3), (1, 80, 512))
    np.testing.assert_array_equal(mask[0], prepared.mask)
    np.testing.assert_array_equal(vectors[0], prepared.vectors)


def test_cli_prints_named_detections_with_default_settings(inference, package, tmp_path, capsys) -> None:
    cv2 = pytest.importorskip("cv2")
    image = tmp_path / "a.png"
    assert cv2.imwrite(str(image), _frame(20))
    args = ["--model-package-dir", str(package.root), "--prompts", '["traffic light", "cat"]', "--input", str(image)]

    assert inference.main(args) == 0

    (line,) = capsys.readouterr().out.splitlines()
    assert line.split()[:4] == ["class=0", "name=traffic", "light", f"score={20 / 255:.3f}"]


def test_cli_finds_named_example_regions_after_the_names(inference, package, pyneat, tmp_path, capsys) -> None:
    cv2 = pytest.importorskip("cv2")
    image = tmp_path / "a.png"
    assert cv2.imwrite(str(image), _frame(20))
    examples = '[{"name": "this cup", "box": [0, 0, 64, 64]}]'
    args = ["--model-package-dir", str(package.root), "--prompts", '["cat"]', "--examples", examples]

    assert inference.main([*args, "--input", str(image)]) == 0
    # The example region of the input image is encoded once, after the name.
    assert pyneat.components["visual_prompt_encoder"].build.return_value.run.call_count == 1
    assert capsys.readouterr().out.startswith("class=0 name=cat")

    with pytest.raises(SystemExit) as nothing_to_find:
        inference.main(["--model-package-dir", str(package.root), "--input", str(image)])
    assert nothing_to_find.value.code != 0


def test_accuracy_scores_public_predictions_with_sparse_category_ids(
    load_script, inference, package, pyneat, tmp_path, monkeypatch
) -> None:
    cv2 = pytest.importorskip("cv2")
    accuracy = load_script("accuracy")
    image_dir = tmp_path / "coco/val2017"
    image_dir.mkdir(parents=True)
    assert cv2.imwrite(str(image_dir / "image.png"), _frame(9, 320, 640))
    assert cv2.imwrite(str(image_dir / "empty.png"), _frame(9, 320, 640))
    categories = [
        {"id": 90, "name": "toothbrush"},
        *({"id": index, "name": f"class {index}"} for index in range(1, 80)),
    ]
    ground_truth = MagicMock(dataset={"categories": categories})
    ground_truth.getImgIds.return_value = [42, 43]
    ground_truth.loadImgs.return_value = [
        {"id": 42, "file_name": "image.png", "width": 640, "height": 320},
        {"id": 43, "file_name": "empty.png", "width": 640, "height": 320},
    ]
    monkeypatch.setattr(accuracy, "COCO", MagicMock(return_value=ground_truth))
    scorer = MagicMock()
    scorer.params.maxDets = [1, 10, 100]
    scorer.stats_as_dict = dict.fromkeys(accuracy.METRICS.values(), 0.5)
    monkeypatch.setattr(accuracy, "COCOeval_faster", MagicMock(return_value=scorer))
    # Low scores and more than ten rows must reach COCO unchanged. Class index 79 maps to category ID 90.
    per_image = iter([np.array([[64, 160, 320, 480, 0.0015, 79]] * 11, np.float32), np.empty((0, 6), np.float32)])
    pyneat.decode_bbox.side_effect = lambda outputs, *, strict: [_Output(next(per_image))]
    pyneat.__version__ = "test"
    output = tmp_path / "report"
    args = [
        *("--mpk", f"text_encoder={package.text_encoder}"),
        *("--mpk", f"visual_prompt_encoder={package.visual_prompt_encoder}"),
        *("--mpk", f"detector={package.detector}"),
    ]

    assert accuracy.main([*args, "--dataset", f"coco-2017-val={tmp_path / 'coco'}", "--output", str(output)]) == 0

    assert scorer.params.imgIds == [42, 43]
    rows = ground_truth.loadRes.call_args.args[0]
    np.testing.assert_allclose(rows, [[42, 64, 0, 256, 320, 0.0015, 90]] * 11, rtol=1e-6)
    report = json.loads((output / "model-report.json").read_text(encoding="utf-8"))
    dataset_report = report["datasets"]["coco-2017-val"]
    assert (dataset_report["evaluated_samples"], dataset_report["available_samples"]) == (2, 2)
    assert dataset_report["details"]["detections"] == 11
    with np.load(output / "prompts_bf16.npz") as prompts:
        assert prompts["text_embeddings"].shape == (1, 80, 512)
        np.testing.assert_array_equal(prompts["prompt_mask"], np.ones((1, 80)))
        np.testing.assert_array_equal(prompts["category_ids"], [*range(1, 80), 90])
        assert prompts["text_embeddings"][0, 79, _word_id("toothbrush") % 512] == 1
        assert prompts["text_embeddings"][0, 0, _word_id("class") % 512] == 1


def _coco_images(cv2: ModuleType, image_dir: Path, count: int) -> list[dict]:
    """PNG files of mixed sizes and random pixels, so each frame's fake detection differs."""
    image_dir.mkdir(parents=True, exist_ok=True)
    sizes = [(480, 640), (640, 480), (333, 100), (720, 1280), (640, 640)]
    rng = np.random.default_rng(count)
    records = []
    for index in range(count):
        height, width = sizes[index % len(sizes)]
        name = f"{index}.png"
        assert cv2.imwrite(str(image_dir / name), rng.integers(0, 256, (height, width, 3), np.uint8))
        records.append({"id": 100 + index, "file_name": name})
    return records


def test_queued_predictions_match_infer(load_script, inference, package, tmp_path, model_dir) -> None:
    """The queued loop pushes the tensors infer() runs and returns its boxes, in dataset order."""
    cv2 = pytest.importorskip("cv2")
    accuracy = load_script("accuracy")
    # More images than the queue holds, and not a multiple of it.
    count = 7
    records = _coco_images(cv2, tmp_path / "images", count)
    categories = np.arange(1, 81)

    with _detector_class(inference, model_dir)(package.root) as model:
        prepared = model.encode_prompts(["dog", "person"])
        runner = model.detector.build.return_value
        rows, _ = accuracy.predict(model, prepared, tmp_path / "images", records, categories)
        pushed = [call.args[0] for call in runner.push.call_args_list]

        expected = []
        for record in records:
            image = accuracy.decode_rgb((tmp_path / "images" / record["file_name"]).read_bytes())
            expected.append(accuracy.coco_rows(model.infer(image, prepared), record["id"], categories))
        ran = [call.args[0] for call in runner.run.call_args_list]

    np.testing.assert_array_equal(rows, np.concatenate(expected), strict=True)
    for queued_inputs, sync_inputs in zip(pushed, ran, strict=True):
        for queued_tensor, sync_tensor in zip(queued_inputs, sync_inputs, strict=True):
            np.testing.assert_array_equal(queued_tensor, sync_tensor, strict=True)


def test_baseline_encodes_each_prompt_in_the_graph_layout(load_script, tmp_path) -> None:
    """The FP32 text encoder gets surgery's NCHW token vectors and end-of-text selector, one prompt per slot."""
    baseline = load_script("baseline_accuracy")
    table = np.zeros((49408, 512), np.float32)
    table[:, 0] = np.arange(49408)
    feeds = []

    def run(outputs, feed):
        feeds.append(feed)
        return [np.full((1, 512, 1, 1), 1.01 / np.sqrt(512), np.float32)]

    ids = np.zeros((2, 77), np.int64)
    ids[:, :4] = [[49406, 1001, 1002, END_OF_TEXT], [49406, 1003, END_OF_TEXT, 0]]
    prompts = baseline.encode_prompts(SimpleNamespace(run=run), ids, table)

    assert [feed["token_embeddings"].shape for feed in feeds] == [(1, 512, 1, 77)] * 2
    np.testing.assert_array_equal(feeds[1]["token_embeddings"][0, 0, 0, :4], [49406, 1003, END_OF_TEXT, 0])
    assert feeds[0]["eos_selector"].shape == (1, 1, 1, 77)
    assert [np.flatnonzero(feed["eos_selector"]).tolist() for feed in feeds] == [[3], [2]]
    vectors = prompts["text_embeddings"]
    np.testing.assert_allclose(np.linalg.norm(vectors[0, :2], axis=1), 1, rtol=1e-6)
    assert not vectors[0, 2:].any()
    np.testing.assert_array_equal(prompts["prompt_mask"][0], [1, 1] + [0] * 78)
