from __future__ import annotations

import io
import json
import random
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.errors import ValidationError
from PIL import Image

# The least cosine with the converted model.onnx a build keeps on the 5 fidelity images. Model Compiler 3.0.1.0
# measured w16a16 0.99992 and w8a8 0.99627 on 5 natural images standing in for the imagenet-2012 cal ones, with w8a8
# calibrated on 20 of them, because the registry's archive was not available locally. A floor allows three times the
# measured loss, 1 - cosine, rounded down to three decimals; check it against CI's first fidelity.json.
FIDELITY_FLOORS = {"w16a16": 0.999, "w8a8": 0.988}


def _png(width: int, height: int, colour: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(stream, format="PNG")
    return stream.getvalue()


def _write_archive(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


def _mpk(path: Path, plugins: list[dict], inputs: list[dict]) -> Path:
    manifest = {"plugins": plugins, "input_nodes": inputs}
    return _write_archive(path, {"model_mpk.json": json.dumps(manifest).encode(), "model.elf": b"elf"})


def test_preprocessing_is_the_apps_examples_stretch_and_imagenets_mean_and_std(
    load_script: Callable[[str], ModuleType],
) -> None:
    calibration = load_script("calibration")
    # A portrait image, red above blue, squeezes to 224x224 without a crop: 112 rows of each.
    image = Image.new("RGB", (128, 256), (255, 0, 0))
    image.paste((0, 0, 255), (0, 128, 128, 256))
    stream = io.BytesIO()
    image.save(stream, format="PNG")

    result = calibration.preprocess_image(stream.getvalue())

    assert (calibration.SIZE, result.shape, result.dtype) == (224, (224, 224, 3), np.float32)
    np.testing.assert_allclose(calibration.MEAN, [0.485, 0.456, 0.406])
    np.testing.assert_allclose(calibration.STD, [0.229, 0.224, 0.225])
    red = (np.asarray([1, 0, 0], np.float32) - calibration.MEAN) / calibration.STD
    blue = (np.asarray([0, 0, 1], np.float32) - calibration.MEAN) / calibration.STD
    np.testing.assert_allclose(result[100, 112], red, atol=1e-5)
    np.testing.assert_allclose(result[124, 112], blue, atol=1e-5)


def test_preprocessing_rejects_bytes_that_are_no_image(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")

    with pytest.raises(ValueError, match="cannot decode"):
        calibration.preprocess_image(b"not an image")


def test_selection_is_seeded_and_reads_an_archive(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    names = [f"imagenet/cal2012/n01440764_{index:02d}.JPEG" for index in range(6)]
    # An image outside cal2012 is never selected.
    files = {name: _png(300, 260) for name in [*names, "imagenet/val2012/n01440764_00.JPEG"]}
    archive = _write_archive(tmp_path / "cal.tar.gz", files)
    expected = sorted(names)
    random.Random(42).shuffle(expected)

    selected = calibration.select_names(archive, 42, 2, 3)

    assert selected == expected[2:5]
    assert calibration.load_images(archive, expected[:2]).shape == (2, 224, 224, 3)
    with pytest.raises(ValueError, match="needs 7 images"):
        calibration.select_names(archive, 42, 1, 6)


def test_calibration_and_fidelity_images_never_overlap(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")
    metadata = recipe.load_metadata(recipe.MODEL_DIR)
    selection = metadata["numerical_fidelity"]["selection"]
    w8a8 = recipe.component_parameters(recipe.MODEL_DIR, "w8a8", recipe.COMPONENT_ID)

    # Both take spans of one seeded order: calibration from position 0, fidelity from its offset.
    assert selection["seed"] == recipe.CALIBRATION_SEED
    assert int(w8a8["calibration_samples"]) <= selection["offset"]
    assert int(w8a8["calibration_samples"]) <= 20


def test_every_profile_names_its_precision(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")
    metadata = recipe.load_metadata(recipe.MODEL_DIR)

    profiles = {profile["id"] for profile in metadata["build_profiles"]}

    for profile in profiles:
        assert recipe.component_parameters(recipe.MODEL_DIR, profile, recipe.COMPONENT_ID)["precision"] == profile
    assert profiles == set(FIDELITY_FLOORS)
    assert metadata["numerical_fidelity"]["outputs"] == list(recipe.OUTPUTS)
    with pytest.raises(ValidationError, match="unknown build profile: w32a32"):
        recipe.component_parameters(recipe.MODEL_DIR, "w32a32", recipe.COMPONENT_ID)


def test_quantization_follows_each_precision(
    monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    # Each AFE constructor returns its name and arguments, so the test reads the recipe without the Model Compiler.
    for name in ("QuantizationParams", "SkipCalibration", "bfloat16_scheme", "quantization_scheme"):
        monkeypatch.setattr(recipe, name, lambda *args, _name=name, **kwargs: (_name, args, kwargs))
    monkeypatch.setattr(recipe.CalibrationMethod, "from_str", lambda method: ("CalibrationMethod", (method,), {}))

    (_, _, int8), (_, _, bf16) = (recipe._quantization(precision) for precision in ("w8a8", "w16a16"))

    bf16_scheme = ("bfloat16_scheme", (), {})
    assert int8 == {
        "calibration_method": ("CalibrationMethod", ("mse",), {}),
        "activation_quantization_scheme": (
            "quantization_scheme",
            (),
            {"asymmetric": True, "per_channel": False, "bits": 8},
        ),
        "weight_quantization_scheme": (
            "quantization_scheme",
            (),
            {"asymmetric": False, "per_channel": True, "bits": 8},
        ),
    }
    assert bf16 == {
        "calibration_method": ("SkipCalibration", (), {}),
        "activation_quantization_scheme": bf16_scheme,
        "weight_quantization_scheme": bf16_scheme,
    }
    with pytest.raises(ValueError, match="only the declared w16a16 and w8a8 builds"):
        recipe._quantization("w8a16")


def test_only_the_int8_build_receives_calibration_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    loaded = MagicMock(name="loaded")
    selections = []
    monkeypatch.setattr(recipe, "load_model", lambda *args, **kwargs: loaded)
    monkeypatch.setattr(recipe, "_quantization", lambda precision: precision)
    monkeypatch.setattr(recipe, "select_names", lambda *args: selections.append(args[1:]) or ["a.JPEG"])
    monkeypatch.setattr(recipe, "load_images", lambda dataset, names: np.zeros((len(names), 224, 224, 3), np.float32))

    recipe.quantize(tmp_path / "model.onnx", "w16a16", None)
    bf16 = loaded.quantize.call_args.kwargs["calibration_data"]
    recipe.quantize(tmp_path / "model.onnx", "w8a8", tmp_path / "cal.tgz")
    int8 = loaded.quantize.call_args.kwargs["calibration_data"]

    assert bf16 is None
    assert int8 is not None
    assert selections == [(recipe.CALIBRATION_SEED, 0, 20)]
    with pytest.raises(ValueError, match="requires --dataset"):
        recipe.quantize(tmp_path / "model.onnx", "w8a8", None)


def test_a_compiler_failure_fails_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    # AFE ends a failed quantization or compile with a bare SystemExit, whose exit status would be 0.
    recipe = load_script("compile")
    loaded = MagicMock(name="loaded")
    loaded.quantize.side_effect = SystemExit()
    monkeypatch.setattr(recipe, "load_model", lambda *args, **kwargs: loaded)
    quantized = MagicMock(name="quantized")
    quantized.compile.side_effect = SystemExit()

    with pytest.raises(RuntimeError, match="failed to quantize"):
        recipe.quantize(tmp_path / "model.onnx", "w16a16", None)
    with pytest.raises(RuntimeError, match="failed to compile"):
        recipe.compile_model(quantized, tmp_path / "model")


def test_fidelity_samples_are_the_declared_selection_preprocessed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    selections = []
    monkeypatch.setattr(recipe, "select_names", lambda *args: selections.append(args) or ["first", "second"])
    monkeypatch.setattr(recipe, "load_images", lambda dataset, names: [name.upper() for name in names])

    samples = recipe.fidelity_samples(tmp_path / "dataset")

    selection = recipe.load_metadata(recipe.MODEL_DIR)["numerical_fidelity"]["selection"]
    assert selections == [(tmp_path / "dataset", selection["seed"], selection["offset"], selection["samples"])]
    assert samples == ["FIRST", "SECOND"]


def test_fidelity_reads_the_channels_last_patch_features_in_onnx_order(
    load_script: Callable[[str], ModuleType],
) -> None:
    recipe = load_script("compile")
    onnx_order = np.arange(1536 * 28 * 28, dtype=np.float32).reshape(1, 1536, 28, 28)

    from_channels_last = recipe.patch_features([onnx_order.transpose(0, 2, 3, 1)])

    # A reshape alone would pair the wrong values; the transpose restores the ONNX layout exactly.
    np.testing.assert_array_equal(from_channels_last, onnx_order)
    np.testing.assert_array_equal(recipe.patch_features([onnx_order]), onnx_order)
    with pytest.raises(RuntimeError, match="unexpected patch feature shape"):
        recipe.patch_features([onnx_order[:, :512]])


def test_audit_requires_one_mla_plugin_no_cpu_plugin_and_the_interface(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    output = [{"size": 1536 * 28 * 28 * 4}]
    plugins = [
        {"processor": "EV74", "sequence": 1},
        {"processor": "MLA", "sequence": 2},
        {"processor": "EV74", "sequence": 3, "output_nodes": output},
    ]
    inputs = [{"name": "pixel_values", "size": 3 * 224 * 224 * 4}]

    recipe.audit_mpk(_mpk(tmp_path / "ok.tar.gz", plugins, inputs))

    for name, arguments, message in (
        ("cpu", ([*plugins[:2], {"processor": "A65", "sequence": 3, "output_nodes": output}], inputs), "host=1"),
        ("input", (plugins, [{"name": "pixel_values", "size": 4}]), "input interface"),
        (
            "output",
            ([*plugins[:2], {"processor": "EV74", "sequence": 3, "output_nodes": [{"size": 4}]}], inputs),
            "output interface",
        ),
    ):
        with pytest.raises(RuntimeError, match=message):
            recipe.audit_mpk(_mpk(tmp_path / f"{name}.tar.gz", *arguments))


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (
            ["--compile-invocation", "w8a8", "--fidelity-dataset", "cal.tgz"],
            "a build profile compiles in one invocation named after it",
        ),
        (["--compile-invocation", "w16a16"], "model.yaml declares numerical_fidelity; pass --fidelity-dataset"),
    ],
)
def test_compile_main_rejects_an_incomplete_invocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    load_script: Callable[[str], ModuleType],
    arguments: list[str],
    message: str,
) -> None:
    recipe = load_script("compile")
    source = tmp_path / "model.onnx"
    source.touch()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compile.py",
            "--model",
            str(source),
            "--output-dir",
            str(tmp_path / "out"),
            "--build-profile",
            "w16a16",
            *arguments,
        ],
    )

    with pytest.raises(SystemExit) as stopped:
        recipe.main()

    assert stopped.value.code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_build_holds_one_audited_mpk_that_follows_the_reference(
    compiled: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    (archive,) = sorted((compiled / "model").glob("*_mpk.tar.gz"))

    fidelity = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))

    recipe.audit_mpk(archive)
    assert [metric["name"] for metric in fidelity["metrics"]] == list(recipe.OUTPUTS)
    floor = FIDELITY_FLOORS[build_profile]
    assert all(metric["cosine_similarity"] >= floor for metric in fidelity["metrics"]), fidelity["metrics"]
