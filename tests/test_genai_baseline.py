"""The BF16 checkpoint and the DevKit use the same tasks, image layout and score units."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from model_report import genai_accuracy, genai_baseline, genai_baseline_images
from PIL import Image


def test_baseline_covers_the_same_tasks_and_image_metrics_as_the_devkit():
    assert genai_baseline.TEXT_METRICS.keys() | genai_baseline.IMAGE_METRICS.keys() == genai_accuracy.SCORERS.keys()
    for name, (metric, key) in genai_baseline.IMAGE_METRICS.items():
        assert genai_accuracy.SCORERS[name].args == (name.removesuffix("-val"), metric, f"{key},none")


@pytest.mark.parametrize(
    ("names", "limits", "message"),
    [
        (["other-val"], {}, "supported reference datasets"),
        (["realworldqa-val"], {}, "width and height"),
        (["gsm8k-val"], {"ifeval-val": 10}, "No dataset for limits"),
    ],
)
def test_invalid_dataset_selection_fails_before_loading_the_checkpoint(tmp_path, names, limits, message):
    with pytest.raises(ValueError, match=message):
        genai_baseline.evaluate(tmp_path, dict.fromkeys(names, tmp_path), limits, tmp_path, image_size=None)


@pytest.mark.parametrize(
    ("prompt", "parts"),
    [
        ("where?", ["image", "where?"]),
        ("<image> where?", ["image", " where?"]),
        ("look<image 1>here", ["look", "image", "here"]),
    ],
)
def test_image_position_matches_the_question(prompt, parts):
    content = genai_baseline_images._content(prompt)

    assert [part.get("text", part["type"]) for part in content] == parts


def test_one_image_cannot_fill_two_placeholders():
    with pytest.raises(ValueError, match="single image"):
        genai_baseline_images._content("<image 1><image 2>")


@pytest.mark.parametrize("family", ["lfm2_vl", "qwen3_vl", "qwen3_5", "gemma4"])
def test_reference_image_matches_the_deployed_square_input(family):
    image = Image.new("RGB", (4, 2), "white")
    processor = SimpleNamespace(image_mean=[0.5] * 3)

    resized = genai_baseline_images._resize(image, (4, 4), family, processor)

    assert resized.size == (4, 4)
    assert resized.getpixel((1, 1)) == (255, 255, 255)
    assert resized.getpixel((1, 0)) == ((255, 255, 255) if family == "gemma4" else (127, 127, 127))


@pytest.mark.parametrize("validate_only", [False, True])
def test_ocrbench_counts_only_selected_answers_and_validation_never_generates(tmp_path, monkeypatch, validate_only):
    calls = []
    processor = SimpleNamespace(from_pretrained=lambda *args, **kwargs: object())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoProcessor=processor))
    monkeypatch.setattr(genai_baseline_images, "_inputs", lambda *args: {"input_ids": np.zeros((1, 4))})

    def answer(model, processor, inputs, budget, stops):
        calls.append(budget)
        return "word", 1

    monkeypatch.setattr(genai_baseline_images, "_answer", answer)
    monkeypatch.setattr(genai_baseline_images, "version", lambda _: "test")
    task = SimpleNamespace(
        dataset={"test": ["word", "number"]},
        config=SimpleNamespace(generation_kwargs={"max_new_tokens": 128}, test_split="test", task="ocrbench"),
        doc_to_text=lambda row: "read",
        doc_to_visual=lambda row: [object()],
        doc_to_target=str,
        process_results=lambda row, answers: {"ocrbench_accuracy": int(row == answers[0])},
        aggregation=lambda: {"ocrbench_accuracy": lambda points, args: sum(points) / 1000},
    )

    result = genai_baseline_images.image_score(
        SimpleNamespace(name_or_path="local"),
        task,
        (448, 448),
        4096,
        genai_baseline.IMAGE_METRICS["ocrbench-val"],
        tmp_path,
        validate_only,
    )

    if validate_only:
        assert not calls and not result
    else:
        assert calls == [128, 128]
        assert result["metrics"] == {"ocrbench_accuracy": 0.5}
        assert result["evaluated_samples"] == 2
        records = [json.loads(line) for line in (tmp_path / "answers.jsonl").read_text().splitlines()]
        assert [row["target"] for row in records] == ["word", "number"]
