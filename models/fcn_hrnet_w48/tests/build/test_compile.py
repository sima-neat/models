from __future__ import annotations

import io
import json
import random
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.errors import ValidationError
from PIL import Image


def test_preprocessing_stretches_to_512_and_normalizes_in_rgb(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    # A portrait image, red above blue, stretches without cropping: each colour keeps half the rows.
    image = Image.new("RGB", (100, 300), (255, 0, 0))
    image.paste((0, 0, 255), (0, 150, 100, 300))
    stream = io.BytesIO()
    image.save(stream, format="PNG")

    result = calibration.preprocess_image(stream.getvalue())

    assert result.shape == (512, 512, 3)
    assert result.dtype == np.float32
    red = (np.asarray([255, 0, 0], np.float32) - calibration.MEAN) / calibration.STD
    blue = (np.asarray([0, 0, 255], np.float32) - calibration.MEAN) / calibration.STD
    np.testing.assert_allclose(result[200, 256], red, atol=1e-5)
    np.testing.assert_allclose(result[312, 256], blue, atol=1e-5)


def test_normalization_is_the_imagenet_statistics_in_pixel_units(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")

    np.testing.assert_allclose(calibration.MEAN, np.asarray([0.485, 0.456, 0.406]) * 255, rtol=1e-6)
    np.testing.assert_allclose(calibration.STD, np.asarray([0.229, 0.224, 0.225]) * 255, rtol=1e-6)


def test_calibration_draws_a_seeded_sample_from_the_training_images_only(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
    jpeg: Callable[..., bytes],
    write_archive: Callable[[Path, dict[str, bytes]], Path],
) -> None:
    calibration = load_script("calibration")
    # Each training image has its own red level, so the stacked samples show which images the seed picked.
    names = [f"ade20k-cal/images/training/ADE_train_{index:08d}.jpg" for index in range(6)]
    files = {f"./{name}": jpeg(64, 48, (40 * index, 0, 0)) for index, name in enumerate(names)}
    files["./ade20k-cal/images/validation/ADE_val_00000001.jpg"] = jpeg(64, 48, (255, 255, 255))
    archive = write_archive(tmp_path / "ade20k.tgz", files)

    samples = calibration.calibration_samples(archive, 4)

    assert samples.shape == (4, 512, 512, 3)
    reds = samples[:, 256, 256, 0] * calibration.STD[0] + calibration.MEAN[0]
    np.testing.assert_allclose(reds, [40 * names.index(name) for name in random.Random(42).sample(names, 4)], atol=2)
    with pytest.raises(ValueError, match="cannot select 7 calibration images from 6"):
        calibration.calibration_samples(archive, 7)


def test_fidelity_selection_is_the_declared_seeded_training_sample(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    names = [f"ade20k-cal/images/training/ADE_train_{index:08d}.jpg" for index in range(10)]
    for name in [*names, "ade20k-cal/images/validation/ADE_val_00000001.jpg"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    expected = sorted(names)
    random.Random(42).shuffle(expected)

    assert calibration.fidelity_names(tmp_path, 42, 2, 5) == expected[2:7]
    with pytest.raises(ValueError, match="needs 11 images"):
        calibration.fidelity_names(tmp_path, 42, 6, 5)


@pytest.mark.parametrize("profile_id", ["w16a16", "w8a8"])
def test_compile_reads_each_declared_build_profile(load_script: Callable[[str], ModuleType], profile_id: str) -> None:
    recipe = load_script("compile")
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)

    assert parameters["precision"] == profile_id
    if profile_id == "w8a8":
        assert (parameters["calibration_bins"], parameters["calibration_samples"]) == (2048, 20)


def test_compile_rejects_an_undeclared_build_profile(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValidationError, match="unknown build profile: w8a16"):
        recipe.component_parameters(recipe.MODEL_DIR, "w8a16", recipe.COMPONENT_ID)


def test_logits_come_back_in_onnx_order(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")
    logits = np.random.RandomState(0).normal(size=recipe.LOGITS_SHAPE)

    np.testing.assert_array_equal(recipe._logits([logits.transpose(0, 2, 3, 1)]), logits)
    np.testing.assert_array_equal(recipe._logits([logits]), logits)
    with pytest.raises(RuntimeError, match="unexpected logits shape"):
        recipe._logits([logits[:, :, :64]])


def test_fidelity_compares_the_quantized_logits_with_the_cut_onnx_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    fidelity = recipe.load_metadata(recipe.MODEL_DIR)["numerical_fidelity"]
    images = {"images/training/a.jpg": 1.0, "images/training/b.jpg": 2.0}
    onnx_inputs, sessions = [], []

    class Session:
        def __init__(self, path: str, providers: list[str]) -> None:
            sessions.append(path)

        def run(self, outputs: None, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            onnx_inputs.append(feeds["image"].shape)
            return [np.full(recipe.LOGITS_SHAPE, feeds["image"][0, 0, 0, 0], np.float32)]

    def channels_last_logits(value: float) -> np.ndarray:
        logits = np.full((1, 128, 128, 150), value, np.float32)
        logits[..., -1] += 1
        return logits

    candidate = MagicMock()
    # The compiler returns the logits channels-last. Each image's last class comes back 1 too high.
    candidate.execute.side_effect = [[channels_last_logits(value)] for value in images.values()]
    cut = tmp_path / "cut.onnx"
    monkeypatch.setattr(recipe, "prepare_model", lambda source, output_dir: cut)
    monkeypatch.setattr(recipe, "fidelity_names", lambda dataset, seed, offset, samples: list(images))
    monkeypatch.setattr(recipe, "read_images", lambda dataset, names: dict(images))
    monkeypatch.setattr(recipe, "preprocess_image", lambda value: np.full((512, 512, 3), value, np.float32))
    monkeypatch.setattr(recipe, "ort", MagicMock(InferenceSession=Session))

    report = recipe.measure_fidelity(tmp_path / "model.onnx", candidate, tmp_path / "cal", fidelity, "w8a8")

    # The reference is the graph surgery.py cut, which ends at the same logits as the compiled graph.
    assert sessions == [str(cut)]
    assert onnx_inputs == [(1, 3, 512, 512)] * 2
    assert (report["model_id"], report["build_profile_id"], report["samples"]) == (recipe.MODEL_ID, "w8a8", 2)
    (metric,) = report["metrics"]
    assert metric["name"] == "logits"
    assert metric["max_absolute_error"] == 1.0
    assert metric["mean_absolute_error"] == pytest.approx(1 / 150)


def test_mpk_interface_is_the_float32_onnx_interface(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")

    assert recipe.INPUT_BYTES == {"image": 3 * 512 * 512 * 4}
    assert recipe.OUTPUT_BYTES == [150 * 128 * 128 * 4]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--compile-invocation", "model"], "a build profile compiles in one invocation named after it"),
        (["--compile-invocation", "w16a16"], "pass --fidelity-dataset"),
    ],
)
def test_compile_main_rejects_an_unknown_invocation_or_missing_fidelity_dataset(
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
        ["compile.py", "--model", str(source), "--output-dir", str(tmp_path / "out"), "--build-profile", "w16a16"]
        + arguments,
    )

    with pytest.raises(SystemExit) as stopped:
        recipe.main()

    assert stopped.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(("precision", "calibrates"), [("w8a8", True), ("w16a16", False)])
def test_quantization_calibrates_only_int8_activations(
    load_script: Callable[[str], ModuleType], precision: str, calibrates: bool
) -> None:
    recipe = load_script("compile")

    recipe._quantization(precision, 2048 if calibrates else None)

    arguments = recipe.QuantizationParams.call_args.kwargs
    calibration = recipe.HistogramMSEMethod.return_value if calibrates else recipe.SkipCalibration.return_value
    assert arguments["calibration_method"] is calibration
    if calibrates:
        recipe.HistogramMSEMethod.assert_called_once_with(2048)
        assert arguments["biascorr_type"] is recipe.BiasCorrectionType.REGULAR


def test_quantization_rejects_an_undeclared_precision(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValueError, match="unsupported precision: w8a16"):
        recipe._quantization("w8a16", None)


@pytest.mark.parametrize("precision", ["w16a16", "w8a8"])
def test_only_the_int8_build_quantizes_with_calibration_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], precision: str
) -> None:
    recipe = load_script("compile")
    parameters = {"precision": precision}
    if precision == "w8a8":
        parameters |= {"calibration_bins": 2048, "calibration_samples": 2}
    drawn = []

    def samples(dataset: Path, count: int) -> np.ndarray:
        drawn.append(count)
        return np.zeros((count, 4, 4, 3), np.float32)

    monkeypatch.setattr(recipe, "component_parameters", lambda model_dir, profile_id, component_id: parameters)
    monkeypatch.setattr(recipe, "calibration_samples", samples)
    cut = tmp_path / "cut.onnx"
    monkeypatch.setattr(recipe, "prepare_model", lambda source, output_dir: cut)

    with pytest.raises(RuntimeError, match="expected one MPK"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", precision, tmp_path / "ade20k.tgz")

    # The compiler reads the graph surgery.py cut, not the converted source.
    assert recipe.onnx_source.call_args.args[0] == str(cut)

    data = recipe.load_model.return_value.quantize.call_args.kwargs["calibration_data"]
    if precision == "w8a8":
        assert drawn == [2]
        assert data is recipe.convert_data_generator_to_iterable.return_value
    else:
        assert drawn == []
        assert data is None


def test_the_int8_build_requires_the_calibration_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    parameters = {"precision": "w8a8", "calibration_bins": 2048, "calibration_samples": 2}
    monkeypatch.setattr(recipe, "component_parameters", lambda model_dir, profile_id, component_id: parameters)

    with pytest.raises(ValueError, match="requires --dataset"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", None)
    assert not (tmp_path / "out").exists()


def test_surgery_cuts_the_final_resize_and_returns_the_head_logits(
    tmp_path: Path, load_script: Callable[[str], ModuleType], fcn_hrnet_converted_like: Callable[..., Path]
) -> None:
    import onnx

    surgery = load_script("surgery")

    cut = onnx.load(surgery.prepare_model(fcn_hrnet_converted_like(tmp_path / "model.onnx"), tmp_path / "graph"))

    assert [node.op_type for node in cut.graph.node] == ["Conv"]
    assert [node.output[0] for node in cut.graph.node] == ["logits"]
    assert [initializer.name for initializer in cut.graph.initializer] == ["weight"]
    shapes = {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in cut.graph.output}
    assert shapes == {"logits": [1, 150, 128, 128]}


def test_surgery_rejects_logits_that_a_final_resize_does_not_produce(
    tmp_path: Path, load_script: Callable[[str], ModuleType], fcn_hrnet_converted_like: Callable[..., Path]
) -> None:
    surgery = load_script("surgery")

    with pytest.raises(ValueError, match="the logits do not come from one Resize"):
        surgery.prepare_model(fcn_hrnet_converted_like(tmp_path / "model.onnx", last="Relu"), tmp_path / "graph")


@pytest.mark.parametrize("case", ["valid", "two_mla", "host", "shared_object", "logits", "input"])
def test_mpk_audit_requires_one_mla_segment_and_the_declared_interface(
    tmp_path: Path,
    case: str,
    load_script: Callable[[str], ModuleType],
    write_archive: Callable[[Path, dict[str, bytes]], Path],
    fcn_hrnet_mpk_manifest: Callable[[ModuleType], dict],
) -> None:
    recipe = load_script("compile")
    manifest = fcn_hrnet_mpk_manifest(recipe)
    plugins = manifest["plugins"]
    if case == "two_mla":
        plugins.insert(2, {"sequence": 2, "processor": "MLA"})
    elif case == "host":
        plugins.insert(2, {"sequence": 2, "processor": "A65"})
    elif case == "logits":
        plugins[-1]["output_nodes"][0]["size"] //= 2
    elif case == "input":
        manifest["input_nodes"][0]["name"] = "input"
    files = {"model.elf": b"elf", "model_mpk.json": json.dumps(manifest).encode()}
    if case == "shared_object":
        files["libhost.so"] = b""
    archive = write_archive(tmp_path / "model_mpk.tar.gz", files)

    if case == "valid":
        recipe.audit_mpk(archive)
    else:
        with pytest.raises(RuntimeError):
            recipe.audit_mpk(archive)
