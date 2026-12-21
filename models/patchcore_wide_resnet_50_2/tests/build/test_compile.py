from __future__ import annotations

import io
import json
import random
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.errors import ValidationError
from model_registry.model import load_model as load_metadata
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

    selected = calibration.calibration_names(archive, 42, 2, 3)

    assert selected == expected[2:5]
    assert calibration.prepare_calibration_data(archive, 2).shape == (2, 224, 224, 3)
    with pytest.raises(ValueError, match="needs 7 images"):
        calibration.calibration_names(archive, 42, 1, 6)


def test_calibration_and_fidelity_images_never_overlap(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")
    calibration = load_script("calibration")
    selection = load_metadata(recipe.MODEL_DIR)["numerical_fidelity"]["selection"]
    w8a8 = recipe.component_parameters(recipe.MODEL_DIR, "w8a8", recipe.COMPONENT_ID)

    # Both take spans of one seeded order: calibration from position 0, fidelity from its offset.
    assert selection["seed"] == calibration.CALIBRATION_SEED
    assert int(w8a8["calibration_samples"]) <= selection["offset"]


def test_every_profile_names_its_precision(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")
    metadata = load_metadata(recipe.MODEL_DIR)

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
    quantize = load_script("quantize")
    # Each AFE constructor returns its name and arguments, so the test reads the recipe without the Model Compiler.
    defines = ModuleType("afe.apis.defines")
    for name in ("QuantizationParams", "SkipCalibration", "bfloat16_scheme", "quantization_scheme"):
        setattr(defines, name, lambda *args, _name=name, **kwargs: (_name, args, kwargs))
    defines.CalibrationMethod = SimpleNamespace(from_str=lambda method: ("CalibrationMethod", (method,), {}))
    monkeypatch.setitem(sys.modules, "afe.apis.defines", defines)

    (_, _, int8), (_, _, bf16) = (
        quantize.quantization_config({"precision": precision}) for precision in ("w8a8", "w16a16")
    )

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
    with pytest.raises(ValueError, match="supports only w8a8 and w16a16"):
        quantize.quantization_config({"precision": "w8a16"})


class _Build:
    """Stands in for AFE in compile_model and records each step in order."""

    def __init__(self, quantize_error: BaseException | None = None, compile_error: BaseException | None = None):
        self.steps: list[tuple[str, Any]] = []
        self.quantize_error, self.compile_error = quantize_error, compile_error

    def install(self, recipe: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
        build = self

        class Quantized:
            def compile(self, **arguments: Any) -> None:
                build.steps.append(("compile", arguments))
                if build.compile_error is not None:
                    raise build.compile_error
                (Path(arguments["output_path"]) / "model_mpk.tar.gz").touch()

        class Loaded:
            def quantize(self, **arguments: Any) -> Quantized:
                build.steps.append(("quantize", arguments))
                if build.quantize_error is not None:
                    raise build.quantize_error
                return Quantized()

        monkeypatch.setattr(recipe, "onnx_source", lambda *args, **kwargs: self.steps.append(("import", kwargs)))
        monkeypatch.setattr(recipe, "load_model", lambda importer, target: Loaded())
        monkeypatch.setattr(recipe, "quantization_config", lambda parameters: f"{parameters['precision']} config")
        monkeypatch.setattr(
            recipe, "prepare_calibration_data", lambda dataset, count: f"{count} images of {dataset.name}"
        )
        monkeypatch.setattr(recipe, "convert_data_generator_to_iterable", lambda data: ("calibration", data))
        monkeypatch.setattr(recipe, "DataGenerator", lambda feeds: feeds)
        monkeypatch.setattr(recipe, "InputName", str)
        monkeypatch.setattr(recipe, "fidelity_samples", lambda dataset: f"samples of {dataset.name}")
        monkeypatch.setattr(
            recipe,
            "compare_patch_features",
            lambda source, quantized, samples: self.steps.append(("fidelity", samples)) or "compared",
        )
        monkeypatch.setattr(
            recipe,
            "write_fidelity_report",
            lambda model_dir, profile, compared, output_dir, **kwargs: self.steps.append(("report", kwargs)),
        )
        monkeypatch.setattr(
            recipe,
            "audit_float32_single_mla_mpk",
            lambda archive, inputs, outputs, **kwargs: self.steps.append(("audit", (inputs, outputs, kwargs))),
        )


@pytest.mark.parametrize("profile", ["w16a16", "w8a8"])
def test_a_build_checks_fidelity_before_compiling_and_calibrates_only_when_declared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], profile: str
) -> None:
    recipe = load_script("compile")
    build = _Build()
    build.install(recipe, monkeypatch)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path / "runner"))
    (tmp_path / "runner").mkdir()

    archive = recipe.compile_model(
        tmp_path / "model.onnx", tmp_path / "out", profile, tmp_path / "cal", tmp_path / "fid"
    )

    assert [step for step, _ in build.steps] == ["import", "quantize", "fidelity", "report", "compile", "audit"]
    arguments = dict(build.steps)
    assert arguments["import"] == {"shape_dict": {"pixel_values": (1, 3, 224, 224)}, "layout": "NCHW"}
    calibration = {"w16a16": None, "w8a8": ("calibration", {"pixel_values": "20 images of cal"})}[profile]
    assert arguments["quantize"]["calibration_data"] == calibration
    assert arguments["quantize"]["quantization_config"] == f"{profile} config"
    assert arguments["quantize"]["model_name"] == f"patchcore_wide_resnet_50_2_{profile}"
    assert arguments["fidelity"] == "samples of fid"
    assert arguments["report"] == {"reference": recipe.REFERENCE}
    # The MPK returns the grid channels last.
    kernel = {"w16a16": "cast_transform", "w8a8": "dequantization_transform"}[profile]
    assert arguments["audit"] == (
        {"pixel_values": [1, 3, 224, 224]},
        [(1, 28, 28, 1536)],
        {"output_kernel": kernel},
    )
    compile_arguments = dict(arguments["compile"])
    # The compiler writes into a temporary directory, removed afterwards; only the audited archive is copied out.
    build_dir = Path(compile_arguments.pop("output_path"))
    assert build_dir.parent == tmp_path / "runner"
    assert not build_dir.exists()
    compile_arguments.pop("log_level")
    assert compile_arguments == {}
    assert archive == tmp_path / "out" / "model" / "model_mpk.tar.gz"
    assert sorted(path.name for path in archive.parent.iterdir()) == [archive.name]


def test_int8_build_requires_a_calibration_dataset_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    _Build().install(recipe, monkeypatch)

    with pytest.raises(ValueError, match="w8a8 requires --dataset"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", None, tmp_path / "fid")

    assert not (tmp_path / "out").exists()


def test_a_compiler_failure_fails_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    # AFE ends a failed quantization or compile with a bare SystemExit, whose exit status would be 0.
    recipe = load_script("compile")
    _Build(quantize_error=SystemExit()).install(recipe, monkeypatch)
    with pytest.raises(RuntimeError, match="failed to quantize"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "quantize", "w16a16", None, tmp_path / "fid")
    assert not (tmp_path / "quantize").exists()

    _Build(compile_error=SystemExit()).install(recipe, monkeypatch)
    with pytest.raises(RuntimeError, match="failed to compile"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "compile", "w16a16", None, tmp_path / "fid")
    assert not (tmp_path / "compile" / "model").exists()


def test_an_archive_that_fails_the_audit_never_reaches_the_component_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    _Build().install(recipe, monkeypatch)
    monkeypatch.setattr(recipe, "audit_float32_single_mla_mpk", MagicMock(side_effect=RuntimeError("invalid MPK")))

    with pytest.raises(RuntimeError, match="invalid MPK"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w16a16", None, tmp_path / "fid")
    assert not (tmp_path / "out" / "model").exists()


def test_fidelity_samples_are_the_declared_selection_preprocessed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    selections = []
    monkeypatch.setattr(calibration, "calibration_names", lambda *args: selections.append(args) or ["first", "second"])
    monkeypatch.setattr(calibration, "load_images", lambda dataset, names: [name.upper() for name in names])

    samples = calibration.fidelity_samples(tmp_path / "dataset")

    selection = load_metadata(calibration.MODEL_DIR)["numerical_fidelity"]["selection"]
    assert selections == [(tmp_path / "dataset", selection["seed"], selection["offset"], selection["samples"])]
    assert samples == ["FIRST", "SECOND"]


def test_fidelity_pairs_the_channels_last_patch_features_in_onnx_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    onnx_order = np.arange(1536 * 28 * 28, dtype=np.float32).reshape(1, 1536, 28, 28)
    session = MagicMock(name="session")
    session.run.return_value = [onnx_order]
    monkeypatch.setattr(recipe, "open_session", lambda source: session)
    monkeypatch.setattr(recipe, "InputName", str)
    quantized = MagicMock(name="quantized")
    quantized.execute.return_value = [onnx_order.transpose(0, 2, 3, 1)]
    sample = np.zeros((224, 224, 3), np.float32)

    (compared,) = recipe.compare_patch_features(tmp_path / "model.onnx", quantized, [sample])

    # A reshape alone would pair the wrong values; the transpose restores the ONNX layout exactly.
    expected, actual = compared["patch_features"]
    np.testing.assert_array_equal(actual, expected)
    assert session.run.call_args.args[1]["pixel_values"].shape == (1, 3, 224, 224)
    quantized.execute.return_value = [onnx_order[:, :512]]
    with pytest.raises(RuntimeError, match="unexpected patch_features shape"):
        recipe.compare_patch_features(tmp_path / "model.onnx", quantized, [sample])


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

    kernel = {"w16a16": "cast_transform", "w8a8": "dequantization_transform"}[build_profile]
    recipe.audit_float32_single_mla_mpk(
        archive, {"pixel_values": [1, 3, 224, 224]}, [(1, 28, 28, 1536)], output_kernel=kernel
    )
    assert [metric["name"] for metric in fidelity["metrics"]] == list(recipe.OUTPUTS)
    floor = FIDELITY_FLOORS[build_profile]
    assert all(metric["cosine_similarity"] >= floor for metric in fidelity["metrics"]), fidelity["metrics"]
