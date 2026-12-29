from __future__ import annotations

import io
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from model_utils.compile import audit_float32_single_mla_mpk


def test_calibration_returns_the_seeded_cal2017_images_without_the_compiler(
    numbered_coco: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in [name for name in sys.modules if name.partition(".")[0] in {"afe", "sima_utils"}]:
        monkeypatch.setitem(sys.modules, name, None)

    images = load_script("calibration").prepare_calibration_data(numbered_coco, 20)

    assert images.shape == (20, 320, 320, 3) and images.dtype == np.float32
    # The seeded draw leaves out 12. A fixed prefix would give 0 to 19, and no val2017 number (21 to 24) appears.
    numbers = [19, 17, 18, 1, 6, 20, 7, 8, 2, 4, 0, 14, 3, 13, 11, 5, 10, 16, 9, 15]
    # Each image is one color, red 255, green 0 and its number as blue, and stretching leaves no border.
    expected = np.array([[255, 0, number] for number in numbers]) / 127.5 - 1
    for row, column in ((0, 0), (160, 160), (319, 319)):
        np.testing.assert_allclose(images[:, row, column], expected, atol=1e-6)


def test_w8a8_quantizes_the_calibration_images_at_the_model_input(
    numbered_coco: Path, tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    # The compiler's data wrappers pass the {input name: batch} mapping through; the build stops at quantize.
    sys.modules["afe.apis.defines"].InputName.side_effect = str
    sys.modules["sima_utils.data.data_generator"].DataGenerator.side_effect = dict
    sys.modules["afe.core.utils"].convert_data_generator_to_iterable.side_effect = dict
    quantize = recipe.load_model.return_value.quantize
    quantize.side_effect = RuntimeError("stop after quantize")

    with pytest.raises(RuntimeError, match="stop after quantize"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", numbered_coco)

    batches = quantize.call_args.kwargs["calibration_data"]
    assert list(batches) == ["images"]
    expected = load_script("calibration").prepare_calibration_data(numbered_coco, 20)
    np.testing.assert_array_equal(batches["images"], expected, strict=True)


INT8_ACTIVATIONS = {"asymmetric": True, "per_channel": False, "bits": 8}
INT8_WEIGHTS = {"asymmetric": False, "per_channel": True, "bits": 8}


@pytest.mark.parametrize(
    ("profile_id", "calibrates", "activations", "weights"),
    [
        ("w8a8", True, INT8_ACTIVATIONS, INT8_WEIGHTS),
        ("w16a16", False, "bfloat16", "bfloat16"),
    ],
)
def test_quantization_calibrates_only_int8_activations(
    load_script: Callable[[str], ModuleType],
    profile_id: str,
    calibrates: bool,
    activations: dict | str,
    weights: dict | str,
) -> None:
    quantize = load_script("quantize")
    recipe = load_script("compile")
    defines = sys.modules["afe.apis.defines"]
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)
    # Each scheme stands for its own arguments, so the test tells the activation and weight formats apart.
    defines.quantization_scheme.side_effect = lambda **scheme: scheme
    defines.bfloat16_scheme.side_effect = lambda: "bfloat16"

    quantize.quantization_config(parameters)

    arguments = defines.QuantizationParams.call_args.kwargs
    assert parameters.get("calibration_samples") == (20 if calibrates else None)
    assert arguments["activation_quantization_scheme"] == activations
    assert arguments["weight_quantization_scheme"] == weights
    calibration = defines.HistogramMSEMethod.return_value if calibrates else defines.SkipCalibration.return_value
    assert arguments["calibration_method"] is calibration
    if calibrates:
        defines.HistogramMSEMethod.assert_called_once_with(2048)
        assert arguments["biascorr_type"] is defines.BiasCorrectionType.REGULAR


def test_the_int8_build_requires_a_calibration_dataset_before_writing(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValueError, match="w8a8 requires --dataset"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", None)

    with pytest.raises(ValueError, match="cannot select 20 calibration images from 0 cal2017 images"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", tmp_path)

    assert not (tmp_path / "out").exists()


def test_a_failed_audit_publishes_no_mpk(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")

    def compile(output_path: str, log_level: int) -> None:
        # An MPK whose manifest has no MLA segment, as a fallback to the host would leave.
        manifest = b"{}"
        Path(output_path).mkdir()
        with tarfile.open(Path(output_path) / "model_mpk.tar.gz", "w:gz") as stream:
            info = tarfile.TarInfo("model_mpk.json")
            info.size = len(manifest)
            stream.addfile(info, io.BytesIO(manifest))

    recipe.load_model.return_value.quantize.return_value.compile.side_effect = compile

    with pytest.raises(RuntimeError, match="invalid MPK"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w16a16", None)

    assert list((tmp_path / "out" / "model").iterdir()) == []


def test_compiled_build_holds_one_audited_mpk(
    compiled: Path, model_dir: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    archives = sorted((compiled / "model").glob("*_mpk.tar.gz"))

    assert [archive.name for archive in archives] == [f"{model_dir.name}_{build_profile}_mpk.tar.gz"]
    surgery = load_script("surgery")
    audit_float32_single_mla_mpk(
        archives[0], {surgery.INPUT: surgery.INPUT_SHAPE}, [surgery.OUTPUT_SHAPES[name] for name in surgery.OUTPUTS]
    )
