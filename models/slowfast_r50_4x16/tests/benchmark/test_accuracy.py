from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

CLASSES = 400


@pytest.fixture
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    pytest.importorskip("cv2")
    return load_script("accuracy")


def test_mpk_argument_names_exactly_the_model_component(script: ModuleType) -> None:
    assert script.parse_mpks(["model=/data/slowfast_r50_4x16_mpk.tar.gz"]) == Path("/data/slowfast_r50_4x16_mpk.tar.gz")
    with pytest.raises(SystemExit, match="exactly model=<path>"):
        script.parse_mpks(["backbone=/data/slowfast_r50_4x16_mpk.tar.gz"])


def test_prefetched_clips_keep_their_order(script: ModuleType) -> None:
    items = list(range(script.PREFETCH * 3 + 1))

    assert list(script.prefetched(lambda item: item * 2, items)) == [item * 2 for item in items]


@pytest.mark.parametrize("case", ["valid", "size", "nan"])
def test_decode_requires_400_finite_logits(script: ModuleType, case: str) -> None:
    logits = np.arange(CLASSES, dtype=np.float32).reshape(1, CLASSES)
    if case == "size":
        logits = logits[:, :-1]
    if case == "nan":
        logits[0, 7] = np.nan

    if case == "valid":
        assert script.decode(logits, "val/a.mp4").tolist() == list(range(CLASSES))
    else:
        with pytest.raises(ValueError, match="unexpected logits for val/a.mp4"):
            script.decode(logits, "val/a.mp4")


def test_evaluate_ranks_classes_by_logit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: ModuleType
) -> None:
    labels = {
        "categories": [{"id": index, "name": f"action {index}"} for index in range(CLASSES)],
        "videos": [{"id": 1, "file_name": "a.mp4"}, {"id": 2, "file_name": "b.mp4"}],
        "annotations": [{"video_id": 1, "category_id": 3}, {"video_id": 2, "category_id": 7}],
    }
    (tmp_path / "annotations").mkdir()
    (tmp_path / "annotations" / "labels_val.json").write_text(json.dumps(labels), encoding="utf-8")
    monkeypatch.setattr(script, "read_clip", lambda path: np.zeros((32, 1, 1, 3), np.float32))
    # Class 3 ranks first and class 7 fifth for every clip.
    logits = np.zeros(CLASSES, np.float32)
    logits[[3, 11, 12, 13, 7]] = [5, 4, 3, 2, 1]

    result = script.evaluate(tmp_path, lambda clip: logits)

    assert result["metrics"] == {"top1_accuracy": 0.5, "top5_accuracy": 1.0}
    assert (result["split"], result["evaluated_samples"], result["available_samples"]) == ("val", 2, 2)


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
