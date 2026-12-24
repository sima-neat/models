from __future__ import annotations

import io
import json
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model import load_model as load_metadata
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parents[2]
# The checkpoint's ImageNet normalization, written out so a wrong constant in calibration.py fails.
MEAN = np.asarray([0.485, 0.456, 0.406], np.float32)
STD = np.asarray([0.229, 0.224, 0.225], np.float32)
CENTRE = 112


def _png(image: Image.Image) -> bytes:
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def _numbered_png(index: int) -> bytes:
    """A small image whose red level, 40 * index, survives preprocessing and identifies it."""
    return _png(Image.new("RGB", (260, 300), (40 * index, 0, 0)))


def _image_indices(samples: np.ndarray) -> list[int]:
    """The numbers of _numbered_png images, read back from their preprocessed centre pixels."""
    red = samples[:, CENTRE, CENTRE, 0] * STD[0] + MEAN[0]
    return [int(value) for value in np.rint(red * 255 / 40)]


def test_preprocessing_resizes_the_shortest_edge_then_crops_the_centre(
    load_script: Callable[[str], ModuleType],
) -> None:
    calibration = load_script("calibration")
    # A 512x1024 portrait, red in its top 384 rows, resizes to 232x464, where red fills 174 rows. The centre crop
    # starts at row 120, so red ends at row 54. Resizing to 256 instead would move the boundary to row 48.
    image = Image.new("RGB", (512, 1024), (0, 0, 255))
    image.paste((255, 0, 0), (0, 0, 512, 384))

    result = calibration.preprocess_image(_png(image))

    assert result.shape == (224, 224, 3)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result[50, CENTRE], (np.asarray([1, 0, 0]) - MEAN) / STD, atol=1e-5)
    np.testing.assert_allclose(result[58, CENTRE], (np.asarray([0, 0, 1]) - MEAN) / STD, atol=1e-5)


def test_preprocessing_keeps_a_232_pixel_shorter_side_and_crops_the_centre(
    load_script: Callable[[str], ModuleType],
) -> None:
    calibration = load_script("calibration")
    # A 232x464 portrait already has a shorter side of 232, so it is cropped from column 4 and row 120 without
    # resampling. Its 4 green columns fall outside the crop, and its red top 174 rows end at crop row 54. Resizing
    # to 224 instead would keep the green columns; resizing to 256 would move the boundary to row 48.
    image = Image.new("RGB", (232, 464), (0, 0, 255))
    image.paste((255, 0, 0), (0, 0, 232, 174))
    image.paste((0, 255, 0), (0, 0, 4, 464))

    result = calibration.preprocess_image(_png(image))

    assert result.shape == (224, 224, 3)
    assert result.dtype == np.float32
    red, blue = (np.asarray([1, 0, 0]) - MEAN) / STD, (np.asarray([0, 0, 1]) - MEAN) / STD
    np.testing.assert_allclose(result[0, 0], red, atol=1e-5)
    np.testing.assert_allclose(result[53, CENTRE], red, atol=1e-5)
    np.testing.assert_allclose(result[54, CENTRE], blue, atol=1e-5)
    np.testing.assert_allclose(result[223, 0], blue, atol=1e-5)


def test_preprocessing_rounds_the_crop_offset_like_torchvision(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    # A 232x235 image keeps its size and has 11 spare rows. torchvision's CenterCrop starts at
    # round(11 / 2) = 6, not 5, so the 6 green rows on top stay out of the crop.
    image = Image.new("RGB", (232, 235), (255, 0, 0))
    image.paste((0, 255, 0), (0, 0, 232, 6))

    result = calibration.preprocess_image(_png(image))

    np.testing.assert_allclose(result[0, CENTRE], (np.asarray([1, 0, 0]) - MEAN) / STD, atol=1e-5)


def test_calibration_data_is_a_seeded_sample_of_cal2012(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    files = {f"imagenet/cal2012/n01440764_{index}.JPEG": _numbered_png(index) for index in range(6)}
    files["imagenet/val2012/ILSVRC2012_val_00000001.JPEG"] = _png(Image.new("RGB", (256, 256), (0, 255, 0)))
    archive = tmp_path / "cal.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))

    samples = calibration.prepare_calibration_data(archive, 4)

    assert (samples.shape, samples.dtype) == ((4, 224, 224, 3), np.float32)
    # The seed-42 draw of four from six; a fixed prefix would return 0, 1, 2, 3.
    assert _image_indices(samples) == [5, 0, 4, 2]
    with pytest.raises(ValueError, match="calibration requires 7 images, but .* has 6"):
        calibration.prepare_calibration_data(archive, 7)


def test_fidelity_samples_are_the_declared_seeded_selection(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    (tmp_path / "cal2012").mkdir()
    for index in range(6):
        (tmp_path / "cal2012" / f"n01440764_{index}.JPEG").write_bytes(_numbered_png(index))

    samples = calibration.fidelity_samples(tmp_path)

    # model.yaml declares the first 5 of a seed-42 shuffle of cal2012/.
    assert _image_indices(np.stack(samples)) == [3, 1, 2, 4, 0]
    (tmp_path / "cal2012" / "n01440764_5.JPEG").unlink()
    (tmp_path / "cal2012" / "n01440764_4.JPEG").unlink()
    with pytest.raises(ValueError, match="fidelity selection needs 5 images"):
        calibration.fidelity_samples(tmp_path)


def test_validation_labels_come_from_the_labels_file(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    categories = [{"id": index, "wnid": f"n{index:08d}", "name": f"class {index}"} for index in range(1000)]
    labels = {
        "categories": categories,
        "images": [
            {"id": 7, "file_name": "ILSVRC2012_val_00000007.JPEG", "width": 500, "height": 375},
            {"id": 2, "file_name": "ILSVRC2012_val_00000002.JPEG", "width": 500, "height": 375},
        ],
        "annotations": [{"id": 7, "image_id": 7, "category_id": 999}, {"id": 2, "image_id": 2, "category_id": 0}],
    }
    path = tmp_path / "annotations" / "labels_val2012.json"
    path.parent.mkdir()
    path.write_text(json.dumps(labels), encoding="utf-8")

    assert calibration.validation_labels(tmp_path) == {
        "val2012/ILSVRC2012_val_00000002.JPEG": 0,
        "val2012/ILSVRC2012_val_00000007.JPEG": 999,
    }
    path.write_text(json.dumps({**labels, "categories": categories[1:]}), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 1000 validation classes, found 999"):
        calibration.validation_labels(tmp_path)


@pytest.mark.parametrize(
    ("profile_id", "expected"),
    [
        (
            "w16a16",
            {
                "calibration_method": "skip",
                "activation_quantization_scheme": "bfloat16",
                "weight_quantization_scheme": "bfloat16",
            },
        ),
        (
            "w8a8",
            {
                "calibration_method": "mse",
                "activation_quantization_scheme": {"asymmetric": True, "per_channel": False, "bits": 8},
                "weight_quantization_scheme": {"asymmetric": False, "per_channel": True, "bits": 8},
            },
        ),
    ],
)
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
    # Calibration images are read only for a scheme that calibrates.
    assert ("calibration_samples" in parameters) is (config["calibration_method"] != "skip")


def test_int8_build_requires_a_calibration_dataset_before_writing(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValueError, match="w8a8 requires --dataset"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "model", "w8a8", None)

    assert not (tmp_path / "model").exists()


def test_int8_build_calibrates_the_graph_input_and_returns_the_reloaded_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    dataset = tmp_path / "imagenet"
    (dataset / "cal2012").mkdir(parents=True)
    for index in range(20):
        (dataset / "cal2012" / f"n01440764_{index}.JPEG").write_bytes(_numbered_png(index % 6))
    monkeypatch.setattr(recipe, "InputName", str)
    monkeypatch.setattr(recipe, "audit_float32_single_mla_mpk", MagicMock())
    saved = recipe.AfeModel.load.return_value
    saved.compile.side_effect = lambda output_path, log_level: (
        Path(output_path) / "regnet_x_3_2gf_w8a8_mpk.tar.gz"
    ).touch()

    archive, quantized = recipe.compile_model(tmp_path / "model.onnx", tmp_path / "model", "w8a8", dataset)

    ((feeds,), _) = recipe.DataGenerator.call_args
    assert {name: samples.shape for name, samples in feeds.items()} == {"pixel_values": (20, 224, 224, 3)}
    calibration_data = recipe.load_model.return_value.quantize.call_args.kwargs["calibration_data"]
    assert calibration_data is recipe.convert_data_generator_to_iterable.return_value
    assert archive == tmp_path / "model" / "regnet_x_3_2gf_w8a8_mpk.tar.gz"
    assert archive.is_file()
    # The fidelity comparison runs the model the MPK was compiled from.
    assert quantized is saved


def test_a_failed_audit_publishes_no_mpk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    monkeypatch.setattr(recipe, "audit_float32_single_mla_mpk", MagicMock(side_effect=RuntimeError("invalid MPK")))
    compile = recipe.AfeModel.load.return_value.compile
    compile.side_effect = lambda output_path, log_level: (
        Path(output_path) / "regnet_x_3_2gf_w16a16_mpk.tar.gz"
    ).touch()

    with pytest.raises(RuntimeError, match="invalid MPK"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "model", "w16a16", None)

    assert not list((tmp_path / "model").glob("*_mpk.tar.gz"))
    assert not Path(compile.call_args.kwargs["output_path"]).exists()


def test_only_the_audited_mpk_reaches_the_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    monkeypatch.setattr(recipe, "audit_float32_single_mla_mpk", MagicMock())
    quantized = recipe.load_model.return_value.quantize.return_value

    def save(model_name: str, output_directory: str) -> None:
        for suffix in (".sima", ".sima.json", ".fp32.sima", ".fp32.sima.json"):
            (Path(output_directory) / f"{model_name}{suffix}").touch()

    quantized.save.side_effect = save
    recipe.AfeModel.load.return_value.compile.side_effect = lambda output_path, log_level: (
        Path(output_path) / "regnet_x_3_2gf_w16a16_mpk.tar.gz"
    ).touch()

    archive, _ = recipe.compile_model(tmp_path / "model.onnx", tmp_path / "model", "w16a16", None)

    assert [path.name for path in (tmp_path / "model").iterdir()] == ["regnet_x_3_2gf_w16a16_mpk.tar.gz"]
    assert archive == tmp_path / "model" / "regnet_x_3_2gf_w16a16_mpk.tar.gz"
    # The compiled model is the one saved in, and reloaded from, the removed build directory.
    directory = quantized.save.call_args.kwargs["output_directory"]
    assert recipe.AfeModel.load.call_args.kwargs["network_directory"] == directory
    assert not Path(directory).exists()


def test_compiled_mpk_has_the_declared_interface_and_fidelity(
    compiled: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    parameters = recipe.component_parameters(recipe.MODEL_DIR, build_profile, recipe.COMPONENT_ID)
    declared = load_metadata(recipe.MODEL_DIR)["numerical_fidelity"]
    archive = recipe.find_one_mpk(compiled / recipe.COMPONENT_ID)

    fidelity = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))

    output_kernel = "dequantization_transform" if parameters["precision"] == "w8a8" else "cast_transform"
    recipe.audit_float32_single_mla_mpk(
        archive,
        {parameters["input_name"]: parameters["input_shape"]},
        [(1, recipe.CLASSES)],
        output_kernel=output_kernel,
    )
    assert fidelity["build_profile_id"] == build_profile
    assert (fidelity["status"], fidelity["selection"], fidelity["samples"]) == (
        declared["status"],
        declared["selection"],
        declared["selection"]["samples"],
    )
    assert [metric["name"] for metric in fidelity["metrics"]] == declared["outputs"]
