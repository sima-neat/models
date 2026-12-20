from __future__ import annotations

import hashlib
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

TEXT_INPUTS = {"token_embeddings": (1, 77, 512), "eos_selector": (1, 96, 1)}
# Listed out of alphabetical and calling order, so a test sees the MPK order decide the tensor order.
DETECTOR_INPUTS = {"prompt_mask": (80,), "images": (640, 640, 3), "text_embeddings": (80, 512)}
BUILD = "yolo_world_l_w16a16_w8a8_mixed"


def test_accuracy_meets_expected(accuracy, model_dir: Path, build_profile):
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    result = accuracy["datasets"]["coco-2017-val"]
    assert result["evaluated_samples"] == result["available_samples"] == 5000


class _Tokenizer:
    """CLIP-like IDs: start, one ID per word, end-of-text, padded with end-of-text to 77 and never truncated."""

    def no_truncation(self) -> None:
        pass

    def enable_padding(self, **kwargs: Any) -> None:
        assert kwargs == {"length": 77, "direction": "right", "pad_id": 49407, "pad_token": "<|endoftext|>"}

    def encode(self, name: str) -> SimpleNamespace:
        ids = [49406, *(1000 + sum(map(ord, word)) for word in name.split()), 49407]
        return SimpleNamespace(ids=ids + [49407] * (77 - len(ids)))


def _archive(path: Path, inputs: dict[str, tuple[int, ...]]) -> Path:
    manifest = json.dumps({"input_nodes": [{"name": name} for name in inputs]}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo("component/model_mpk.json")
        info.size = len(manifest)
        archive.addfile(info, io.BytesIO(manifest))
    return path


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """An extracted download: both MPK archives under their package names, with prompt_assets beside them."""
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
    return SimpleNamespace(
        root=tmp_path / "package",
        text_encoder=_archive(tmp_path / f"package/{BUILD}_text_encoder_mpk.tar.gz", TEXT_INPUTS),
        detector=_archive(tmp_path / f"package/{BUILD}_detector_mpk.tar.gz", DETECTOR_INPUTS),
    )


def _word_id(word: str) -> int:
    return 1000 + sum(map(ord, word))


class _Output:
    def __init__(self, value: np.ndarray) -> None:
        self.value = value

    def to_numpy(self, *, copy: bool) -> np.ndarray:
        assert copy
        return self.value.copy()


@pytest.fixture
def pyneat(monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]) -> MagicMock:
    """PyNeat stand-in: the text encoder returns a one-hot vector per first word; the detector returns the payload
    a test sets in `detections`, or, when it is None, one box per frame whose corners and score follow the frame's
    center pixel."""
    module = MagicMock()
    module.detections = None
    module.tensors = []
    module.components = []

    def from_numpy(value: np.ndarray, **kwargs: Any) -> np.ndarray:
        module.tensors.append((value, kwargs))
        return value

    module.Tensor.from_numpy.side_effect = from_numpy

    def encode_text(tensors: list[np.ndarray], timeout_ms: int) -> list[_Output]:
        vector = np.zeros(512, np.float32)
        vector[int(tensors[0][0, 1, 0]) % 512] = 1
        return [_Output(vector)]

    def detect(tensors: list[np.ndarray]) -> list[np.ndarray]:
        return tensors

    def decode_bbox(outputs: list[np.ndarray], *, strict: bool) -> list[_Output]:
        assert strict
        if module.detections is not None:
            return [_Output(module.detections)]
        image = outputs[list(DETECTOR_INPUTS).index("images")]
        red, green = image[320, 320, :2]
        box = [100 + 200 * red, 200 - 100 * green, 300 + 300 * green, 400 + 200 * red, red, 0]
        return [_Output(np.array([box], np.float32))]

    module.decode_bbox.side_effect = decode_bbox

    def model(path: str, options: Any) -> MagicMock:
        component = MagicMock(options=options)
        inputs = TEXT_INPUTS if "text_encoder" in path else DETECTOR_INPUTS
        component.input_specs.return_value = [SimpleNamespace(shape=shape) for shape in inputs.values()]
        runner = component.build.return_value
        if "text_encoder" in path:
            runner.run.side_effect = encode_text
        else:
            runner.run.side_effect = lambda tensors, timeout_ms: detect(tensors)
            # A FIFO queue: pull returns the oldest pushed frame's outputs, or None like Core when none is left.
            runner.queue = deque()
            runner.push.side_effect = lambda tensors: runner.queue.append(detect(tensors)) or True
            runner.pull.side_effect = lambda timeout_ms: (
                SimpleNamespace(tensors=runner.queue.popleft()) if runner.queue else None
            )
        module.components.append(component)
        return component

    module.Model.side_effect = model
    monkeypatch.setitem(sys.modules, "pyneat", module)
    return module


@pytest.fixture
def inference(load_script: Callable[[str], ModuleType], pyneat: MagicMock, package: SimpleNamespace) -> ModuleType:
    return load_script("inference")


def _frame(value: int, height: int = 480, width: int = 640) -> np.ndarray:
    return np.full((height, width, 3), value, np.uint8)


def test_encode_prompts_prepares_names_once_in_order(inference, package, pyneat) -> None:
    with inference.YoloWorldL(package.root) as model:
        prepared = model.encode_prompts(["dog", "person"])

    assert prepared.names == ("dog", "person")
    assert prepared.vectors.shape == (80, 512) and prepared.vectors.dtype == np.float32
    assert prepared.vectors[0, _word_id("dog") % 512] == prepared.vectors[1, _word_id("person") % 512] == 1
    assert not prepared.vectors[2:].any()
    np.testing.assert_array_equal(prepared.mask, [1, 1] + [0] * 78)
    tokens, selector = model.text_encoder.build.return_value.run.call_args.args[0]
    assert tokens.shape == (1, 77, 512) and selector.shape == (1, 96, 1)
    assert tokens[0, 1, 0] == _word_id("person")
    assert np.flatnonzero(selector) == [2]


@pytest.mark.parametrize(
    ("names", "error"),
    [
        ([f"name {index}" for index in range(81)], "1 to 80"),
        (["dog", "dog"], "distinct"),
        (["dog", " ".join(["word"] * 76)], "77-token"),
    ],
)
def test_invalid_names_are_rejected_before_encoding(inference, package, names, error) -> None:
    with inference.YoloWorldL(package.root) as model:
        with pytest.raises(ValueError, match=error):
            model.encode_prompts(names)

    model.text_encoder.build.assert_not_called()


@pytest.mark.parametrize(("height", "width"), [(480, 640), (333, 100)])
def test_prepared_image_matches_calibration(load_script, height, width) -> None:
    cv2 = pytest.importorskip("cv2")
    calibration = load_script("calibration")
    inference = load_script("inference")
    rng = np.random.default_rng(height * width)
    rgb = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    ok, png = cv2.imencode(".png", rgb[:, :, ::-1])
    assert ok

    prepared, letterbox = inference.YoloWorldL.prepare_image(rgb)

    np.testing.assert_array_equal(prepared, calibration.preprocess_image(png.tobytes()), strict=True)
    gain, _, (left, top, _, _) = calibration.letterbox_geometry(width, height)
    assert letterbox == (gain, left, top, width, height)


def test_infer_returns_source_boxes_for_used_slots(inference, package, pyneat) -> None:
    pytest.importorskip("cv2")
    # Rows in the 640x640 input: one inside the image, one in the top padding, one for an unused slot.
    payload = np.array(
        [[64, 160, 320, 480, 0.75, 1], [0, 0, 640, 100, 0.0015, 0], [10, 10, 20, 20, 0.5, 2]], np.float32
    )
    pyneat.detections = payload

    with inference.YoloWorldL(package.root) as model:
        prepared = model.encode_prompts(["dog", "person"])
        wide = model.infer(_frame(5, 320, 640), prepared)
        payload.fill(0)
        pyneat.detections = np.empty((0, 6), np.float32)
        empty = model.infer(_frame(5, 640, 320), prepared)

    # 320x640 letterboxes at gain 1 with 160 rows of padding above.
    np.testing.assert_allclose(wide, [[64, 0, 320, 320, 0.75, 1], [0, 0, 640, 0, 0.0015, 0]])
    assert wide.dtype == empty.dtype == np.float32 and empty.shape == (0, 6)
    mask, image, vectors = model.detector.build.return_value.run.call_args.args[0]
    assert (mask.shape, image.shape) == ((80,), (640, 640, 3))
    np.testing.assert_array_equal(mask, prepared.mask)
    np.testing.assert_array_equal(vectors, prepared.vectors)


def test_mismatched_builds_are_rejected(inference, package, pyneat) -> None:
    package.detector.rename(package.root / "yolo_world_l_other_detector_mpk.tar.gz")

    with pytest.raises(ValueError, match="different builds"):
        inference.YoloWorldL(package.root)

    pyneat.Model.assert_not_called()


def test_cli_prints_named_detections_with_default_settings(inference, package, tmp_path, capsys) -> None:
    cv2 = pytest.importorskip("cv2")
    image = tmp_path / "a.png"
    assert cv2.imwrite(str(image), _frame(20))
    args = ["--model-package-dir", str(package.root), "--prompts", '["traffic light", "cat"]', "--input", str(image)]

    assert inference.main(args) == 0

    (line,) = capsys.readouterr().out.splitlines()
    assert line.split()[:4] == ["class=0", "name=traffic", "light", f"score={20 / 255:.3f}"]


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
    args = ["--mpk", f"text_encoder={package.text_encoder}", "--mpk", f"detector={package.detector}"]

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


def test_queued_predictions_match_infer(load_script, inference, package, tmp_path) -> None:
    """The queued loop pushes the tensors infer() runs and returns its boxes, in dataset order."""
    cv2 = pytest.importorskip("cv2")
    accuracy = load_script("accuracy")
    # More images than the queue holds, and not a multiple of it.
    count = 7
    records = _coco_images(cv2, tmp_path / "images", count)
    categories = np.arange(1, 81)

    with inference.YoloWorldL(package.root) as model:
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


def test_fp32_reference_scores_are_probabilities_without_an_extra_sigmoid(load_script, pyneat) -> None:
    baseline = load_script("fp32_baseline_accuracy")
    outputs = [np.zeros(shape, np.float32) for shape in baseline.OUTPUT_SHAPES]
    outputs[3][0, 20, 20, 7] = 0.75

    result = baseline.decode(outputs, 42, 640, 640, np.arange(80))

    assert result.shape == (1, 7)
    assert result[0, 0] == 42 and result[0, -1] == 7
    assert result[0, -2] == 0.75


def test_fp32_baseline_shares_dataset_and_scoring_and_writes_schema(load_script, pyneat, tmp_path, monkeypatch) -> None:
    cv2 = pytest.importorskip("cv2")
    baseline = load_script("fp32_baseline_accuracy")
    accuracy = sys.modules["accuracy"]
    image_dir = tmp_path / "coco/val2017"
    image_dir.mkdir(parents=True)
    assert cv2.imwrite(str(image_dir / "image.png"), _frame(9, 640, 640))

    categories = [
        {"id": 90, "name": "toothbrush"},
        *({"id": index, "name": f"class {index}"} for index in range(1, 80)),
    ]
    ground_truth = MagicMock(dataset={"categories": categories})
    ground_truth.getImgIds.return_value = [42]
    ground_truth.loadImgs.return_value = [{"id": 42, "file_name": "image.png", "width": 640, "height": 640}]
    monkeypatch.setattr(accuracy, "COCO", MagicMock(return_value=ground_truth))
    scorer = MagicMock()
    scorer.params.maxDets = [1, 10, 100]
    scorer.stats_as_dict = dict.fromkeys(accuracy.METRICS.values(), 0.4)
    monkeypatch.setattr(accuracy, "COCOeval_faster", MagicMock(return_value=scorer))

    onnx_path = tmp_path / "detector.onnx"
    onnx_path.write_bytes(b"fake-onnx")
    prompts_path = tmp_path / "prompts_bf16.npz"
    np.savez(
        prompts_path,
        text_embeddings=np.zeros((1, 80, 512), np.float32),
        prompt_mask=np.ones((1, 80), np.float32),
        category_ids=np.array([*range(1, 80), 90]),
    )
    nhwc_outputs = [np.zeros(shape, np.float32) for shape in baseline.OUTPUT_SHAPES]
    nhwc_outputs[3][0, 20, 20, 79] = 0.75
    nchw_outputs = [value.transpose(0, 3, 1, 2) for value in nhwc_outputs]
    session = MagicMock()
    session.run.return_value = nchw_outputs
    ort = SimpleNamespace(
        SessionOptions=MagicMock,
        get_available_providers=lambda: ["CPUExecutionProvider"],
        InferenceSession=MagicMock(return_value=session),
    )
    monkeypatch.setattr(baseline, "ort", ort)

    output = tmp_path / "out/fp32-baseline.json"
    args = [
        "--onnx",
        str(onnx_path),
        "--prompts",
        str(prompts_path),
        "--dataset",
        f"coco-2017-val={tmp_path / 'coco'}",
        "--output",
        str(output),
    ]
    assert baseline.main(args) == 0

    rows = ground_truth.loadRes.call_args.args[0]
    assert rows.shape == (1, 7)
    assert (rows[0, 0], rows[0, -2], rows[0, -1]) == (42, 0.75, 90)
    assert scorer.params.imgIds == [42]
    result = json.loads(output.read_text(encoding="utf-8"))
    assert set(result) == {
        "evaluated_samples",
        "available_samples",
        "metrics",
        "seconds",
        "onnx_sha256",
        "prompts_sha256",
    }
    assert (result["evaluated_samples"], result["available_samples"]) == (1, 1)
    assert result["onnx_sha256"] == hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    assert result["prompts_sha256"] == hashlib.sha256(prompts_path.read_bytes()).hexdigest()
