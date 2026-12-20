from __future__ import annotations

import json
import sys
import weakref
from collections import deque
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

BUILD = "siglip2_vit_b_16_w16a16"
END, PAD = 1, 0


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["imagenet-2012-val"]["evaluated_samples"] == 50000


def _word_id(word: str) -> int:
    return 1000 + sum(map(ord, word))


def _ids(text: str) -> list[int]:
    """Case-sensitive IDs like SigLIP 2's: one per word, then end-of-sequence, padded with <pad> to 64."""
    ids = [*(_word_id(word) for word in text.split())][:63] + [END]
    return ids + [PAD] * (64 - len(ids))


class _Tokenizer:
    def __init__(self) -> None:
        self.length = None

    def enable_truncation(self, *, max_length: int) -> None:
        self.length = max_length

    def enable_padding(self, **kwargs: Any) -> None:
        assert kwargs == {"length": 64, "pad_id": PAD, "pad_token": "<pad>"}

    def encode(self, text: str) -> SimpleNamespace:
        assert self.length == 64
        return SimpleNamespace(ids=_ids(text))


class _Tensor:
    def __init__(self, array: np.ndarray, options: dict[str, Any]) -> None:
        self.array = array
        self.options = options


class _Output:
    def __init__(self, value: np.ndarray) -> None:
        self.value = value

    def to_numpy(self, *, copy: bool) -> np.ndarray:
        assert copy
        return self.value.copy()


def _pooled_sum(token_embeddings: np.ndarray) -> np.ndarray:
    """A pooling text encoder in miniature: one 768-value output, the sum of every token row."""
    return token_embeddings.sum(axis=1)


def _image_embedding(image: np.ndarray) -> np.ndarray:
    """A stand-in image encoder whose embedding depends on every channel of the first pixels."""
    return image.reshape(-1)[:768][None] + 3


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """An extracted download: both MPK archives at the root, with text_encoder/ holding the tokenizer and table."""
    root = tmp_path / "package"
    assets = root / "text_encoder"
    assets.mkdir(parents=True)
    # Sparse on disk: the real loader reads a full-size table without 750 MiB of fixture values.
    table = np.lib.format.open_memmap(
        assets / "token_embeddings.npy", mode="w+", dtype=np.float32, shape=(256_000, 768)
    )
    rows = np.random.default_rng(0).normal(size=(2002, 768)).astype(np.float32)
    table[1000:3000], table[PAD], table[END] = rows[:2000], rows[2000], rows[2001]
    del table
    (assets / "tokenizer.json").write_text("{}")
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=SimpleNamespace(from_file=_from_file)))
    archives = {}
    for role in ("image_encoder", "text_encoder"):
        archives[role] = root / f"{BUILD}_{role}_mpk.tar.gz"
        archives[role].write_bytes(role.encode())
    return SimpleNamespace(root=root, **archives)


def _from_file(path: str) -> _Tokenizer:
    assert Path(path).name == "tokenizer.json"
    return _Tokenizer()


@pytest.fixture
def pyneat(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """PyNeat stand-in: the text encoder returns _pooled_sum of its token rows, the image encoder _image_embedding."""
    module = MagicMock()
    module.components = []
    # The report header records the runtime.
    module.__version__ = "test"
    module.build_info.return_value = {}
    # A test can advance a clock as each queued output arrives.
    module.on_pull = lambda: None
    module.on_close = lambda: None

    def from_numpy(value: np.ndarray, **kwargs: Any) -> _Tensor:
        assert value.flags.c_contiguous and value.flags.writeable
        assert all(stride > 0 for stride in value.strides)
        return _Tensor(np.array(value), kwargs)

    module.Tensor.from_numpy.side_effect = from_numpy

    def model(path: str, options: Any) -> MagicMock:
        component = MagicMock(path=path, options=options)
        encode = _pooled_sum if "text_encoder" in path else _image_embedding
        runner = component.build.return_value
        runner.close.side_effect = module.on_close
        runner.run.side_effect = lambda tensors, timeout_ms: [_Output(encode(tensors[0].array))]
        # Queued runs return outputs in push order, each computed from its input when it is pulled. Plain functions,
        # unlike a mock's call history, keep no reference to the inputs.
        queued = deque()

        def push(tensors: list[_Tensor]) -> bool:
            queued.append(weakref.ref(tensors[0]))
            return True

        def pull(timeout_ms: int) -> SimpleNamespace | None:
            if not queued:
                return None

            tensor = queued.popleft()()
            assert tensor is not None, "an input was released before its output was pulled"
            module.on_pull()
            return SimpleNamespace(tensors=[_Output(encode(tensor.array))])

        runner.push = push
        runner.pull = pull
        module.components.append(component)
        return component

    module.Model.side_effect = model
    monkeypatch.setitem(sys.modules, "pyneat", module)
    return module


@pytest.fixture
def inference(load_script: Callable[[str], ModuleType], pyneat: MagicMock, package: SimpleNamespace) -> ModuleType:
    return load_script("inference")


def _image(value: int, height: int = 300, width: int = 400) -> np.ndarray:
    return np.random.default_rng(value).integers(0, 256, (height, width, 3), dtype=np.uint8)


def test_encode_text_returns_read_only_unit_lowercase_embeddings(inference, package, pyneat) -> None:
    table = np.load(package.root / "text_encoder/token_embeddings.npy", mmap_mode="r")
    prompts = ["a photo of a cat", "dog"]

    with inference.Siglip2VitB16(package.root) as model:
        embeddings = model.encode_text(prompts)
        again = model.encode_text(("DOG",))

    assert embeddings.shape == (2, 768) and embeddings.dtype == np.float32 and not embeddings.flags.writeable
    for prompt, row in zip(prompts, embeddings):
        expected = table[_ids(prompt)].sum(axis=0)
        np.testing.assert_allclose(row, expected / np.linalg.norm(expected), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(again[0], embeddings[1])


def test_infer_scores_one_image_against_each_prompt(inference, package, pyneat) -> None:
    with inference.Siglip2VitB16(package.root) as model:
        text_embeddings = model.encode_text(["cat", "dog", "a red car"])
        first = model.infer(_image(1), text_embeddings)
        second = model.infer(_image(2, 500, 300), text_embeddings)
        image_embedding = model.encode_image(_image(1))

    assert first.shape == (3,) and first.dtype == np.float32
    np.testing.assert_array_equal(first, model.similarity(image_embedding, text_embeddings))
    np.testing.assert_allclose(first, text_embeddings @ image_embedding, rtol=1e-6)
    assert not np.array_equal(first, second)


def test_image_input_is_big_visions_resize_and_center_crop(inference, pyneat) -> None:
    # At 256x256 the resize is identity. Cropping removes the border, rather than squeezing it into the image.
    pixels = np.zeros((256, 256, 3), np.uint8)
    pixels[16:240, 16:240] = (128, 192, 255)

    prepared = inference.Siglip2VitB16.prepare_image(pixels)

    assert prepared.shape == (224, 224, 3) and prepared.dtype == np.float32
    expected = np.broadcast_to((np.array([128, 192, 255], np.float32) / 255 - 0.5) / 0.5, prepared.shape)
    np.testing.assert_allclose(prepared, expected, atol=1e-6)
    (tensor,) = inference.Siglip2VitB16.image_inputs(pixels)
    np.testing.assert_array_equal(tensor.array, prepared)


def test_image_resize_does_not_antialias_before_sampling(inference) -> None:
    # At 768 -> 256, half-pixel bilinear centers land exactly on source pixels 1, 4, 7, ... .
    # An antialiasing filter would average these with their neighbors.
    pixels = np.zeros((768, 768, 3), np.uint8)
    pixels[1::3, 1::3] = 255
    np.testing.assert_array_equal(inference.Siglip2VitB16.prepare_image(pixels), np.ones((224, 224, 3)))


def test_cli_prints_every_prompt_best_match_first(inference, package, pyneat, tmp_path, capsys) -> None:
    pil_image = pytest.importorskip("PIL.Image")
    image = tmp_path / "frame.png"
    pil_image.fromarray(_image(7)).save(image)
    prompts = ["a photo of a cat", "dog", "a red car"]
    arguments = ["--model-package-dir", str(package.root), "--input", str(image), "--prompts", json.dumps(prompts)]

    assert inference.main(arguments) == 0

    with inference.Siglip2VitB16(package.root) as model:
        expected = dict(zip(prompts, model.infer(_image(7), model.encode_text(prompts)).tolist()))
    printed = [line.removeprefix("score=").split(" prompt=") for line in capsys.readouterr().out.splitlines()]
    # Scores at least 1e-3 apart, so printing a prompt beside another prompt's score fails.
    assert np.diff(sorted(expected.values())).min() > 1e-3
    assert [prompt for _, prompt in printed] == sorted(prompts, key=expected.get, reverse=True)
    assert {prompt: float(score) for score, prompt in printed} == pytest.approx(expected, abs=1e-4)


def test_the_text_check_holds_each_prompts_tokens_rows_and_embedding(tmp_path, load_script) -> None:
    script = load_script("accuracy")
    check = script.load_text_check()
    count = len(check["prompts"])
    assert check["token_ids"].shape == (count, 64)
    assert check["rows"].shape == (len(check["row_ids"]), 768)
    assert check["text_embeds"].shape == (count, 768)
    assert set(check["token_ids"].ravel().tolist()) == set(check["row_ids"].tolist()), "every token ID has its row"
    assert np.isfinite(check["rows"]).all() and np.isfinite(check["text_embeds"]).all()
    # encode_text() lowercases every prompt, so the stored prompts must already be lowercase.
    assert all(prompt == prompt.lower() for prompt in check["prompts"].tolist())
    for ids in check["token_ids"]:
        # The prompt's tokens, then <eos> (1), then <pad> (0) up to 64 tokens: SigLIP 2's tokenizer adds no <bos>, and
        # a prompt's own tokens are never <pad>, <eos>, <bos> or <unk> (0 to 3).
        end = int(np.argmax(ids == 1))
        assert end > 0 and (ids[:end] > 3).all() and ids[end] == 1 and (ids[end + 1 :] == 0).all()
    # A changed file is refused until the script names its SHA-256.
    content = bytearray(script.TEXT_CHECK.read_bytes())
    content[len(content) // 2] ^= 1
    (tmp_path / script.TEXT_CHECK.name).write_bytes(content)
    with pytest.raises(ValueError, match="TEXT_CHECK_SHA256"):
        script.load_text_check(tmp_path / script.TEXT_CHECK.name)


def test_the_text_encoder_check_compares_public_embeddings_with_the_onnx(load_script) -> None:
    script = load_script("accuracy")
    rng = np.random.default_rng(0)
    text_embeds = rng.normal(size=(2, 768)).astype(np.float32)
    check = {"prompts": np.asarray(["itap of a goldfish.", "a origami lion."]), "text_embeds": text_embeds * 5}
    model = MagicMock()
    model.encode_text.return_value = script.normalize(text_embeds)

    assert script.check_text_encoder(model, check) == pytest.approx([1.0, 1.0])
    model.encode_text.assert_called_once_with(["itap of a goldfish.", "a origami lion."])

    model.encode_text.return_value = script.normalize(text_embeds * [[1], [-1]])
    with pytest.raises(ValueError, match="cosine similarities 1.00000, -1.00000, each must be at least 0.99"):
        script.check_text_encoder(model, check)
    model.encode_text.return_value = np.full((2, 768), np.nan, np.float32)
    with pytest.raises(ValueError, match="strays from the FP32 ONNX"):
        script.check_text_encoder(model, check)


def test_class_embeddings_average_normalized_prompt_embeddings(load_script, monkeypatch) -> None:
    script = load_script("accuracy")
    monkeypatch.setattr(script, "TEMPLATES", ("photo {}", "drawing {}"))
    embeddings = {
        "photo cat": [1, 0, 0],
        "drawing cat": [0, 1, 0],
        "photo dog": [-1, 0, 0],
        "drawing dog": [0, 0, 1],
    }
    model = MagicMock()
    model.encode_text.side_effect = lambda prompts: np.array([embeddings[prompt] for prompt in prompts], np.float32)

    actual = script.encode_classes(model, ("cat", "dog"))

    np.testing.assert_allclose(actual, np.array([[1, 1, 0], [-1, 0, 1]]) / np.sqrt(2), atol=1e-6)
    assert actual.dtype == np.float32


def test_class_prompts_are_big_visions_canonicalized_first_synonym(load_script) -> None:
    script = load_script("accuracy")
    texts = script.class_prompts("American robin, Turdus migratorius")
    assert "a photo of a american robin" in texts
    assert texts[-1] == "american robin"
    assert not any("." in text or "," in text for text in texts)


def _write_dataset(directory: Path, labels: list[int]) -> None:
    from PIL import Image

    (directory / "val2012").mkdir(parents=True)
    (directory / "annotations").mkdir()
    names = [f"ILSVRC2012_val_{index:08}.JPEG" for index in range(1, len(labels) + 1)]
    for index, name in enumerate(names):
        Image.fromarray(_image(index, 240 + 30 * index, 320)).save(directory / "val2012" / name, "JPEG")
    document = {
        "categories": [{"id": index} for index in range(1000)],
        "images": [{"id": index, "file_name": name} for index, name in enumerate(names)],
        "annotations": [{"id": index, "image_id": index, "category_id": label} for index, label in enumerate(labels)],
    }
    (directory / "annotations/labels_val2012.json").write_text(json.dumps(document), encoding="utf-8")


def test_accuracy_times_only_image_predictions_of_a_staged_compile_output(
    load_script, package, pyneat, tmp_path, monkeypatch
) -> None:
    pytest.importorskip("PIL")
    script = load_script("accuracy")
    _write_dataset(tmp_path / "imagenet", [0, 1, 2, 1])
    # Compile output: each MPK in its component folder, with the text assets beside the text encoder MPK.
    compiled = tmp_path / "compiled"
    mpks = {}
    for role in ("image_encoder", "text_encoder"):
        (compiled / role).mkdir(parents=True)
        mpks[role] = getattr(package, role).rename(compiled / role / getattr(package, role).name)
    for asset in (package.root / "text_encoder").iterdir():
        asset.rename(compiled / "text_encoder" / asset.name)
    resources = tmp_path / "resources"
    (resources / "licenses").mkdir(parents=True)
    classes = ("tench", "goldfish", "great white shark")
    monkeypatch.setattr(script, "MIN_TEXT_COSINE", -2.0)
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(script, "time", SimpleNamespace(monotonic=lambda: clock.now))

    def encode_classes(model, real=script.encode_classes):
        clock.now += 100
        return real(model, classes)

    monkeypatch.setattr(script, "encode_classes", encode_classes)
    pyneat.on_pull = lambda: setattr(clock, "now", clock.now + 1)
    pyneat.on_close = lambda: setattr(clock, "now", clock.now + 50)

    arguments = [
        f"--mpk=image_encoder={mpks['image_encoder']}",
        f"--mpk=text_encoder={mpks['text_encoder']}",
        f"--dataset=imagenet-2012-val={tmp_path / 'imagenet'}",
        f"--resources={resources}",
        f"--output={tmp_path / 'report'}",
    ]
    assert script.main(arguments) == 0

    report = json.loads((tmp_path / "report/model-report.json").read_text())
    result = report["datasets"]["imagenet-2012-val"]
    assert (result["evaluated_samples"], result["available_samples"]) == (4, 4)
    # One second per image output. The 100 s of text encoding and the 50 s runner close stay out of the prediction time.
    assert result["details"]["inference_seconds"] == 4.0


PROMPTS = ["cat", "dog", "a red car", "tench", "goldfish", "a great white shark"]


def _write_images(directory: Path, count: int) -> list[str]:
    """PNG images of mixed sizes, in landscape and portrait, named in dataset order."""
    from PIL import Image

    names = [f"image_{index}.png" for index in range(count)]
    for index, name in enumerate(names):
        height, width = (180 + 20 * index, 240) if index % 2 else (240, 150 + 25 * index)
        Image.fromarray(_image(index, height, width)).save(directory / name)
    return names


def test_queued_predictions_match_infer(load_script, inference, package, pyneat, tmp_path) -> None:
    pytest.importorskip("PIL")
    script = load_script("accuracy")
    # More images than the queue depth, with a partial last queue.
    names = _write_images(tmp_path, 9)
    labels = {name: index % len(PROMPTS) for index, name in enumerate(names)}

    with inference.Siglip2VitB16(package.root) as model:
        class_embeddings = script.encode_classes(model, PROMPTS)
        top1, top5, _ = script.predict(model, class_embeddings, tmp_path, names, labels)

        rankings = []
        for name in names:
            image = script.decode_rgb((tmp_path / name).read_bytes())
            scores = model.infer(image, class_embeddings)
            np.testing.assert_array_equal(scores, class_embeddings @ model.encode_image(image))
            rankings.append(np.argsort(-scores, kind="stable")[:5].tolist())

    assert top1 == sum(ranked[0] == labels[name] for name, ranked in zip(names, rankings))
    assert top5 == sum(labels[name] in ranked for name, ranked in zip(names, rankings))
    assert len({tuple(ranked) for ranked in rankings}) > 1


def test_hits_count_the_label_among_the_top_ranked_classes(load_script, inference, package, pyneat, tmp_path):
    pytest.importorskip("PIL")
    script = load_script("accuracy")
    names = _write_images(tmp_path, 6)

    with inference.Siglip2VitB16(package.root) as model:
        class_embeddings = script.encode_classes(model, PROMPTS)
        rankings = []
        for name in names:
            scores = model.infer(script.decode_rgb((tmp_path / name).read_bytes()), class_embeddings)
            rankings.append(np.argsort(-scores, kind="stable").tolist())
        # Image i's label is its class at rank i: ranks 0 to 4 are top-5 hits and only rank 0 a top-1 hit.
        labels = {name: ranked[index] for index, (name, ranked) in enumerate(zip(names, rankings))}

        assert script.predict(model, class_embeddings, tmp_path, names, labels)[:2] == (1, 5)


def test_a_stray_text_encoder_stops_the_stage_before_any_image(load_script, inference, package, pyneat, tmp_path):
    script = load_script("accuracy")
    # The labels name one image that does not exist, so reading it would fail: the check must stop the stage first.
    labels = {
        "categories": [{"id": index} for index in range(1000)],
        "images": [{"id": 1, "file_name": "ILSVRC2012_val_00000001.JPEG"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 0}],
    }
    (tmp_path / "annotations").mkdir()
    (tmp_path / "annotations" / "labels_val2012.json").write_text(json.dumps(labels), encoding="utf-8")
    arguments = [
        f"--mpk=image_encoder={package.image_encoder}",
        f"--mpk=text_encoder={package.text_encoder}",
        f"--dataset=imagenet-2012-val={tmp_path}",
        f"--resources={package.root}",
        f"--output={tmp_path / 'report'}",
    ]

    # _pooled_sum's embeddings are far from the stored FP32 ones.
    with pytest.raises(ValueError, match="the text encoder strays from the FP32 ONNX"):
        script.main(arguments)
    pyneat.components[0].build.assert_not_called()
    assert not (tmp_path / "report").exists()
