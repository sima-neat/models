from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

# Digit i of the test dataset has i + 1 bright rows, and the stand-in for the device reads the digit back from them.
DIGITS = 6


def _digit(value: int) -> np.ndarray:
    image = np.zeros((28, 28), np.uint8)
    image[4 : 5 + value, 6:22] = 255
    return image


def _recognize(image: np.ndarray) -> list[np.ndarray]:
    logits = np.zeros((1, 10), np.float32)
    logits[0, np.count_nonzero(image[:, 14] > 127) - 1] = 5
    return [logits]


@pytest.mark.parametrize("ink_on_paper", [False, True])
def test_inference_cli_prints_the_digit_of_a_crop(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    build_mpk: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    ink_on_paper: bool,
) -> None:
    cv2 = pytest.importorskip("cv2")
    pyneat_runners(_recognize)
    crop = cv2.resize(_digit(3), (280, 280), interpolation=cv2.INTER_NEAREST)
    path = tmp_path / "crop.png"
    assert cv2.imwrite(str(path), 255 - crop if ink_on_paper else crop)

    inference = load_script("inference")

    assert inference.main(["--model-package-dir", str(build_mpk.parent), "--input", str(path)]) == 0
    probability = np.exp(5) / (np.exp(5) + 9)
    assert capsys.readouterr().out == f"digit=3 probability={probability:.3f}\n"


def test_preparation_keeps_an_mnist_digit_and_weighs_the_rgb_channels(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable
) -> None:
    pytest.importorskip("cv2")
    pyneat_runners(_recognize)
    prepare_image = load_script("inference").MnistCnn.prepare_image

    np.testing.assert_array_equal(prepare_image(_digit(3)), _digit(3), strict=True)
    # A green digit has no red, the only channel Neat's own conversion keeps.
    green = np.stack([np.zeros((28, 28), np.uint8), _digit(3), np.zeros((28, 28), np.uint8)], axis=-1)
    assert prepare_image(green).max() == 150
    with pytest.raises(ValueError, match="uint8"):
        prepare_image(_digit(3) / 255)


def test_queued_accuracy_scores_each_digit_in_order(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, build_mpk: Path, tmp_path: Path
) -> None:
    pytest.importorskip("cv2")
    runners = pyneat_runners(_recognize)
    digits = np.stack([_digit(value) for value in range(DIGITS)])
    dataset, output = tmp_path / "mnist", tmp_path / "out"
    dataset.mkdir()
    (dataset / "t10k-images-idx3-ubyte").write_bytes(bytes(16) + digits.tobytes())
    # The digits fill the queue of four and leave a tail. The first and the last label are wrong.
    (dataset / "t10k-labels-idx1-ubyte").write_bytes(bytes(8) + bytes([9, 1, 2, 3, 4, 9]))

    args = ["--mpk", f"model={build_mpk}", "--dataset", f"mnist-default={dataset}", "--output", str(output)]
    assert load_script("accuracy").main(args) == 0

    np.testing.assert_array_equal([image for (image,) in runners[-1].inputs], digits)
    scored = json.loads((output / "model-report.json").read_text(encoding="utf-8"))["datasets"]["mnist-default"]
    assert scored["metrics"] == {"top1_accuracy": 4 / 6}
    assert (scored["evaluated_samples"], scored["available_samples"]) == (6, 6)


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["mnist-default"]["evaluated_samples"] == 10000
