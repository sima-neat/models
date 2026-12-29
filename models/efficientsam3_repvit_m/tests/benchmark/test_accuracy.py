from __future__ import annotations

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

BUILD = "efficientsam3_repvit_m_w16a16"
WORDS = {"dog": 1929, "person": 2533}


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


class _Tokenizer:
    @staticmethod
    def from_file(path: str) -> _Tokenizer:
        assert Path(path).name == "tokenizer.json"
        return _Tokenizer()

    def no_truncation(self) -> None: ...

    def no_padding(self) -> None: ...

    def encode(self, text: str) -> SimpleNamespace:
        return SimpleNamespace(ids=[49406, *(WORDS[word] for word in text.split()), 49407])


class _Output:
    def __init__(self, value: np.ndarray) -> None:
        self.value = value

    def to_numpy(self, *, copy: bool) -> np.ndarray:
        return self.value.copy() if copy else self.value


def _encode(tensors: list[np.ndarray]) -> list[_Output]:
    """A stand-in text encoder: each token's row holds its ID."""
    (rows,) = tensors
    ids = rows[0].argmax(axis=1).astype(np.float32)
    return [_Output(np.repeat(ids[None, :, None], 256, axis=2))]


def _detect(tensors: list[np.ndarray]) -> list[_Output]:
    """A stand-in image model: for "dog", query 3 fills the image's right half, and "person" finds nothing."""
    pixels, text = tensors
    assert pixels.shape == (1008, 1008, 3) and text[0, 16].sum() == 3
    detections = np.zeros((1, 200, 6), np.float32)
    masks = np.full((192, 192, 200), -1, np.float32)
    if text[0, 1, 0] == WORDS["dog"]:
        detections[0, 3] = [504, 0, 1008, 1058.4, 0.8, 0]
        masks[:, 96:, 3] = 1
    return [_Output(detections), _Output(masks)]


@pytest.fixture
def pyneat(load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace load_script's PyNeat stand-in with one whose two models run _encode and _detect."""
    module = MagicMock(models=[])
    module.Tensor.from_numpy.side_effect = lambda value, copy, layout: np.array(value)

    def model(path: str, options: Any) -> MagicMock:
        run = _encode if "text_encoder" in path else _detect
        component = MagicMock()
        runner = component.build.return_value
        runner.run.side_effect = lambda tensors, timeout_ms: run(tensors)
        queued: deque = deque()
        runner.push = lambda tensors: queued.append(tensors) or True
        runner.pull = lambda timeout_ms: SimpleNamespace(tensors=run(queued.popleft()))
        module.models.append(component)
        return component

    module.Model.side_effect = model
    monkeypatch.setitem(sys.modules, "pyneat", module)
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=_Tokenizer))
    return module


@pytest.fixture
def package(tmp_path: Path) -> Path:
    root = tmp_path / "package"
    (root / "tokenizer").mkdir(parents=True)
    (root / "tokenizer/tokenizer.json").touch()
    for role in ("text_encoder", "image_model"):
        (root / f"{BUILD}_{role}_mpk.tar.gz").write_text(role)
    return root


def test_one_encoded_prompt_serves_every_image(pyneat, package, load_script: Callable[[str], ModuleType]) -> None:
    inference = load_script("inference")
    wide, tall = np.zeros((100, 200, 3), np.uint8), np.zeros((300, 100, 3), np.uint8)

    with inference.Efficientsam3RepvitM(package) as model:
        dog, person = model.encode_prompt("dog"), model.encode_prompt("person")
        first, second, nothing = model.infer(wide, dog), model.infer(tall, dog), model.infer(wide, person)

    text_encoder, image_model = pyneat.models
    assert text_encoder.build.return_value.run.call_count == 2
    text_encoder.build.assert_called_once()
    image_model.build.assert_called_once()
    # Boxes scale from 1008x1008 input pixels and are not clipped.
    np.testing.assert_allclose(first.boxes, [[100, 0, 200, 105]], rtol=1e-6)
    np.testing.assert_allclose(second.boxes, [[50, 0, 100, 315]], rtol=1e-6)
    assert first.scores.tolist() == pytest.approx([0.8])
    assert first.masks.shape == (1, 100, 200) and second.masks.shape == (1, 300, 100)
    assert not first.masks[0, :, :99].any() and first.masks[0, :, 101:].all()
    assert nothing.boxes.shape == (0, 4) and nothing.masks.shape == (0, 100, 200)


def test_a_prompt_longer_than_the_context_is_rejected(
    pyneat, package, load_script: Callable[[str], ModuleType]
) -> None:
    model = load_script("inference").Efficientsam3RepvitM(package)

    assert len(model.tokenize("dog " * 14)) == 16
    with pytest.raises(ValueError, match="17 tokens, more than 16"):
        model.tokenize("dog " * 15)
    with pytest.raises(ValueError, match="nonempty"):
        model.tokenize(" ")


def test_an_image_larger_than_the_source_limit_is_rejected(load_script: Callable[[str], ModuleType]) -> None:
    model = load_script("inference").Efficientsam3RepvitM

    assert model.prepare_image(np.zeros((1, 4096, 3), np.uint8)).shape == (1008, 1008, 3)
    for shape, size in (((1, 4097, 3), "4097x1"), ((4097, 1, 3), "1x4097")):
        with pytest.raises(ValueError, match=f"image {size} exceeds 4096 pixels"):
            model.prepare_image(np.zeros(shape, np.uint8))


def test_the_command_line_prints_each_object(
    pyneat, package, load_script: Callable[[str], ModuleType], tmp_path: Path, capsys
) -> None:
    inference = load_script("inference")
    image = tmp_path / "image.png"
    assert inference.cv2.imwrite(str(image), np.zeros((100, 200, 3), np.uint8))

    inference.main(["--model-package-dir", str(package), "--prompt", "dog", "--input", str(image)])

    assert capsys.readouterr().out == "score=0.800 box=[100.0, 0.0, 200.0, 105.0] mask_pixels=10000\n"


def test_each_image_keeps_the_best_queries_of_all_prompts(load_script: Callable[[str], ModuleType]) -> None:
    best = load_script("utils.accuracy_helpers").BestQueries(3)

    for category, scores in ((1, [0.1, 0.9, 0.3]), (7, [0.5, 0.05, 0.95]), (9, [0.5, 0.2, 0.1])):
        detections = np.zeros((3, 6), np.float32)
        detections[:, 4] = scores
        best.add(category, detections, np.stack([np.full((2, 2), score, np.float32) for score in scores]))

    detections, masks = best.selected()
    assert detections[:, 4].tolist() == pytest.approx([0.95, 0.9, 0.5])
    # The earlier prompt keeps a tied score, and each kept query keeps its own mask.
    assert best.categories.tolist() == [7, 1, 7]
    assert masks[:, 0, 0].tolist() == pytest.approx([0.95, 0.9, 0.5])


@pytest.fixture
def encoded_masks(load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep each mask as an array where COCO's RLE encoder would compress it."""

    def encode(masks: np.ndarray) -> list[np.ndarray]:
        assert masks.dtype == np.uint8 and masks.flags.f_contiguous
        return list(masks.transpose(2, 0, 1).astype(bool))

    helpers = load_script("utils.accuracy_helpers")
    monkeypatch.setattr(helpers, "mask_util", SimpleNamespace(encode=encode))


def _dataset(cv2: ModuleType, root: Path) -> list[dict]:
    records = [
        {"id": 5, "file_name": "a.png", "width": 200, "height": 100},
        {"id": 9, "file_name": "b.png", "width": 100, "height": 300},
    ]
    for record in records:
        assert cv2.imwrite(str(root / record["file_name"]), np.zeros((record["height"], record["width"], 3), np.uint8))
    return records


def test_queued_predictions_match_the_public_infer(
    pyneat, package, encoded_masks, load_script: Callable[[str], ModuleType], tmp_path: Path
) -> None:
    script = load_script("accuracy")
    pyneat.RunOptions = SimpleNamespace
    records = _dataset(script.cv2, tmp_path)

    with script.Efficientsam3RepvitM(package) as model:
        detections, _ = script.predict(model, ["person", "dog"], [1, 18], tmp_path, records)
        expected = model.infer(np.zeros((100, 200, 3), np.uint8), model.encode_prompt("dog"))

    # The first text encoder call serves every image, so only the later public call adds one.
    assert pyneat.models[0].build.return_value.run.call_count == 3
    found = [row for row in detections if row["score"] > 0]
    assert [(row["image_id"], row["category_id"]) for row in found] == [(5, 18), (9, 18)]
    x, y, width, height = found[0]["bbox"]
    assert [x, y, x + width, y + height] == pytest.approx(expected.boxes[0].tolist())
    np.testing.assert_array_equal(found[0]["segmentation"], expected.masks[0])


def test_coco_scores_every_sampled_image_with_boxes_and_masks_apart(
    load_script: Callable[[str], ModuleType], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("accuracy")
    # COCO's IDs are sparse, and its file does not promise an order.
    categories = [{"id": 90, "name": "toothbrush"}, *({"id": i, "name": f"class {i}"} for i in range(79, 0, -1))]
    ground_truth = MagicMock(dataset={"categories": categories})
    ground_truth.getImgIds.return_value = [9, 5]
    ground_truth.loadRes.side_effect = lambda rows: rows
    monkeypatch.setattr(script, "COCO", lambda path: ground_truth)
    scorers = {}

    def scorer(truth, results, iou_type, print_function):
        assert truth is ground_truth
        values = dict.fromkeys(script.LABELS.values(), {"bbox": 0.5, "segm": 0.25}[iou_type])
        params = SimpleNamespace(maxDets=[1, 10, 100], imgIds=None)
        scorers[iou_type] = MagicMock(results=results, params=params, stats_as_dict=values)
        return scorers[iou_type]

    monkeypatch.setattr(script, "COCOeval_faster", scorer)
    # Image 9 has no prediction, and COCO must still count its objects as missed.
    row = {"image_id": 5, "category_id": 90, "bbox": [0.0, 0.0, 2.0, 2.0], "score": 0.5, "segmentation": "rle"}

    truth, image_ids, available, names, category_ids = script.load_dataset(tmp_path, None)
    stats, _ = script.evaluate(truth, [row], image_ids)

    assert (image_ids, available) == ([5, 9], 2)
    assert category_ids == [*range(1, 80), 90]
    assert names == [*(f"class {index}" for index in range(1, 80)), "toothbrush"]
    assert scorers["bbox"].params.imgIds == scorers["segm"].params.imgIds == [5, 9]
    assert scorers["bbox"].results == [{key: row[key] for key in row if key != "segmentation"}]
    assert scorers["segm"].results == [{key: row[key] for key in row if key != "bbox"}]
    assert (stats["coco_map"], stats["coco_mask_map"]) == (0.5, 0.25)


def test_the_baseline_maps_the_board_layouts_onto_the_onnx_graphs(
    pyneat, encoded_masks, load_script: Callable[[str], ModuleType], tmp_path: Path
) -> None:
    pytest.importorskip("onnxruntime")
    baseline = load_script("baseline_accuracy")
    (tmp_path / "tokenizer.json").touch()
    records = _dataset(baseline.accuracy.cv2, tmp_path)
    text_encoder, image_model = MagicMock(), MagicMock()

    def encode(outputs, feeds):
        assert outputs == ["text_features"]
        return [_encode([feeds["token_one_hot"]])[0].value]

    def detect(outputs, feeds):
        # The ONNX graph takes channels-first pixels and returns channels-first masks.
        assert outputs == ["detections", "mask_logits"] and feeds["pixel_values"].shape == (1, 3, 1008, 1008)
        detections, masks = _detect([feeds["pixel_values"][0].transpose(1, 2, 0), feeds["text"]])
        return [detections.value, masks.value.transpose(2, 0, 1)[None]]

    text_encoder.run.side_effect, image_model.run.side_effect = encode, detect
    model = baseline.OnnxEfficientsam3RepvitM(tmp_path, image_model, text_encoder)
    prompts = [(1, model.encode_prompt("person")), (18, model.encode_prompt("dog"))]

    rows = [row for record in records for row in baseline.detect(model, prompts, tmp_path, record) if row["score"] > 0]

    assert [(row["image_id"], row["category_id"]) for row in rows] == [(5, 18), (9, 18)]
    assert rows[0]["bbox"] == pytest.approx([100, 0, 100, 105])
    mask = rows[0]["segmentation"]
    assert mask.shape == (100, 200) and not mask[:, :99].any() and mask[:, 101:].all()
