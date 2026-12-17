from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

RECORD = {"id": 7, "height": 300, "width": 400}
CATEGORY_IDS = list(range(1, 81))


@pytest.fixture
def accuracy_script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("accuracy")


def test_accuracy_script_restates_the_interface_of_surgery(
    accuracy_script: ModuleType, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")

    assert list(accuracy_script.COMPONENTS) == surgery.COMPONENTS
    assert accuracy_script.INPUTS == {name: tuple(surgery.INTERFACES[name]["inputs"]) for name in surgery.COMPONENTS}
    assert accuracy_script.OUTPUTS == {name: tuple(surgery.INTERFACES[name]["outputs"]) for name in surgery.COMPONENTS}
    for constant in ("IMAGE_SIZE", "QUERIES", "CLASSES", "MASK_SIZE", "PIXEL_LAYERS"):
        assert getattr(accuracy_script, constant) == getattr(surgery, constant), constant


def _one_instance(script: ModuleType) -> tuple[np.ndarray, np.ndarray]:
    """Decoder outputs in which every query is "no object" except query 3, which is class 5 with a mask over the
    top-left quarter of the input."""
    classes = np.full((1, script.QUERIES, script.CLASSES + 1), -10.0, np.float32)
    classes[0, :, script.CLASSES] = 10.0
    classes[0, 3] = -10.0
    classes[0, 3, 5] = 10.0
    masks = np.full((script.MASK_SIZE, script.MASK_SIZE, script.QUERIES), -10.0, np.float32)
    masks[: script.MASK_SIZE // 2, : script.MASK_SIZE // 2, 3] = 10.0
    return classes, masks


def test_decode_picks_the_top_query_class_pairs_and_scores_masks(accuracy_script: ModuleType) -> None:
    from faster_coco_eval.core import mask as mask_util

    classes, masks = _one_instance(accuracy_script)

    results = accuracy_script.decode(classes, masks, RECORD, CATEGORY_IDS)

    assert len(results) == accuracy_script.TOP_K
    best = results[0]
    assert (best["image_id"], best["category_id"]) == (RECORD["id"], CATEGORY_IDS[5])
    # The mask's border pixels sit near logit 0 after the bilinear resizes, which lowers the mean probability a little.
    assert best["score"] == pytest.approx(1.0, abs=1e-2)
    binary = mask_util.decode(best["segmentation"]).astype(bool)
    assert binary.shape == (RECORD["height"], RECORD["width"])
    # The top-left quarter of the input is the top-left 150x200 of the image.
    assert binary[:145, :195].all() and not binary[155:].any() and not binary[:, 205:].any()


@pytest.mark.parametrize("case", ["class_layout", "mask_layout", "nan"])
def test_decode_rejects_another_layout_and_non_finite_values(accuracy_script: ModuleType, case: str) -> None:
    classes, masks = _one_instance(accuracy_script)
    match = "unexpected decoder outputs"
    if case == "class_layout":
        classes = classes.transpose(0, 2, 1)
    elif case == "mask_layout":
        masks = masks.transpose(2, 0, 1)
    else:
        masks[0, 0, 0], match = np.nan, "non-finite"

    with pytest.raises(ValueError, match=match):
        accuracy_script.decode(classes, masks, RECORD, CATEGORY_IDS)


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
