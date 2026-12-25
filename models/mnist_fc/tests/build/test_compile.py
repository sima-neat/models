from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest


def test_calibration_data_is_a_seeded_draw_of_scaled_training_digits(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    # Digit i is filled with the value 40 * i, which identifies it after scaling.
    digits = np.repeat(np.arange(6, dtype=np.uint8) * 40, 28 * 28)
    (tmp_path / "train-images-idx3-ubyte").write_bytes(bytes(16) + digits.tobytes())
    (tmp_path / "train-labels-idx1-ubyte").write_bytes(bytes(8) + bytes(range(6)))

    samples = calibration.prepare_calibration_data(tmp_path, 4)

    assert (samples.shape, samples.dtype) == ((4, 28, 28, 1), np.float32)
    # The seed-0 draw of four from six; a fixed prefix would return 0, 1, 2, 3.
    np.testing.assert_allclose(samples[:, 14, 14, 0] * 255 / 40, [3, 5, 0, 1], rtol=1e-6)
    with pytest.raises(ValueError, match="calibration requires 7 digits, but .* has 6"):
        calibration.prepare_calibration_data(tmp_path, 7)


def test_digits_without_a_label_each_are_rejected(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    (tmp_path / "t10k-images-idx3-ubyte").write_bytes(bytes(16 + 2 * 28 * 28))
    (tmp_path / "t10k-labels-idx1-ubyte").write_bytes(bytes(8 + 3))

    with pytest.raises(ValueError, match="2 digits and 3 labels"):
        load_script("calibration").read_split(tmp_path, "test")


INT8 = {
    "calibration_method": "mse",
    "activation_quantization_scheme": {"asymmetric": True, "per_channel": False, "bits": 8},
    "weight_quantization_scheme": {"asymmetric": False, "per_channel": True, "bits": 8},
}
BF16 = {
    "calibration_method": "skip",
    "activation_quantization_scheme": "bfloat16",
    "weight_quantization_scheme": "bfloat16",
}


@pytest.mark.parametrize(("profile_id", "expected"), [("w16a16", BF16), ("w8a8", INT8)])
def test_each_declared_profile_quantizes_with_its_scheme(
    monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], profile_id: str, expected: dict
) -> None:
    recipe = load_script("compile")
    # The compiler's settings as plain data, so the configuration compares as a dictionary.
    defines = SimpleNamespace(
        QuantizationParams=dict,
        CalibrationMethod=SimpleNamespace(from_str=lambda name: name),
        SkipCalibration=lambda: "skip",
        bfloat16_scheme=lambda: "bfloat16",
        quantization_scheme=lambda **scheme: scheme,
    )
    monkeypatch.setitem(sys.modules, "afe.apis.defines", defines)
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)

    config = recipe.quantization_config(parameters)

    assert config == expected
    # Calibration digits are read only for a scheme that calibrates.
    assert ("calibration_samples" in parameters) is (config["calibration_method"] != "skip")


def test_int8_build_requires_a_calibration_dataset_before_writing(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValueError, match="w8a8 requires --dataset"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", None)

    assert not (tmp_path / "out").exists()


def test_a_failed_audit_publishes_no_mpk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    monkeypatch.setattr(recipe, "prepare_calibration_data", MagicMock())
    monkeypatch.setattr(recipe, "audit_float32_single_mla_mpk", MagicMock(side_effect=RuntimeError("invalid MPK")))
    compile = recipe.load_model.return_value.quantize.return_value.compile
    compile.side_effect = lambda output_path, log_level: (Path(output_path) / "w8a8_mpk.tar.gz").touch()

    with pytest.raises(RuntimeError, match="invalid MPK"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", tmp_path)

    assert not list((tmp_path / "out").rglob("*_mpk.tar.gz"))


def test_compiled_mpk_has_the_declared_interface(
    compiled: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    parameters = recipe.component_parameters(recipe.MODEL_DIR, build_profile, recipe.COMPONENT_ID)
    archive = recipe.find_one_mpk(compiled / recipe.COMPONENT_ID)

    output_kernel = "dequantization_transform" if parameters["precision"] == "w8a8" else "cast_transform"
    recipe.audit_float32_single_mla_mpk(
        archive,
        {parameters["input_name"]: parameters["input_shape"]},
        [(1, recipe.CLASSES)],
        output_kernel=output_kernel,
    )
