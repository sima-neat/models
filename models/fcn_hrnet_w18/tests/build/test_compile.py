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
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.errors import ValidationError
from model_registry.model import load_model as load_metadata
from model_utils.compile import audit_float32_single_mla_mpk
from onnx import helper, numpy_helper
from PIL import Image


def _jpeg(width: int, height: int, colour: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(stream, format="JPEG", quality=100)
    return stream.getvalue()


def _write_archive(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


def _export_like(path: Path, last: str = "Resize") -> Path:
    """Save a graph shaped like FCN-HRNet's export: a strided Conv makes 128x128 class logits, and a Resize scales them
    to the input. A `last` other than Resize follows the Resize."""
    weight = numpy_helper.from_array(np.full((150, 3, 4, 4), 0.01, np.float32), "weight")
    scales = numpy_helper.from_array(np.array([1, 1, 4, 4], np.float32), "scales")
    nodes = [helper.make_node("Conv", ["image", "weight"], ["head"], strides=[4, 4])]
    resize = {"mode": "linear", "coordinate_transformation_mode": "half_pixel"}
    if last == "Resize":
        nodes.append(helper.make_node("Resize", ["head", "", "scales"], ["logits"], **resize))
    else:
        nodes.append(helper.make_node("Resize", ["head", "", "scales"], ["resized"], **resize))
        nodes.append(helper.make_node(last, ["resized"], ["logits"]))
    graph = helper.make_graph(
        nodes,
        "export",
        [helper.make_tensor_value_info("image", onnx.TensorProto.FLOAT, [1, 3, 512, 512])],
        [helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, [1, 150, 512, 512])],
        [weight, scales],
    )
    opset = [helper.make_opsetid("", onnx_opset_version())]
    onnx.save(helper.make_model(graph, opset_imports=opset, ir_version=10), path)
    return path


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
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    # Each training image has its own red level, so the stacked samples show which images the seed picked.
    names = [f"ade20k-cal/images/training/ADE_train_{index:08d}.jpg" for index in range(6)]
    files = {f"./{name}": _jpeg(64, 48, (40 * index, 0, 0)) for index, name in enumerate(names)}
    files["./ade20k-cal/images/validation/ADE_val_00000001.jpg"] = _jpeg(64, 48, (255, 255, 255))
    archive = _write_archive(tmp_path / "ade20k.tgz", files)

    samples = calibration.prepare_calibration_data(archive, 4)

    assert samples.shape == (4, 512, 512, 3)
    reds = samples[:, 256, 256, 0] * calibration.STD[0] + calibration.MEAN[0]
    np.testing.assert_allclose(reds, [40 * names.index(name) for name in random.Random(42).sample(names, 4)], atol=2)
    with pytest.raises(ValueError, match="cannot select 7 calibration images from 6"):
        calibration.prepare_calibration_data(archive, 7)


def test_fidelity_selection_is_the_declared_seeded_training_sample(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    names = [f"ade20k-cal/images/training/ADE_train_{index:08d}.jpg" for index in range(10)]
    for index, name in enumerate([*names, "ade20k-cal/images/validation/ADE_val_00000001.jpg"]):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(_jpeg(8, 8, (20 * index, 0, 0)))
    expected = sorted(names)
    random.Random(42).shuffle(expected)

    assert calibration.fidelity_names(tmp_path, 42, 2, 5) == expected[2:7]
    with pytest.raises(ValueError, match="needs 11 images"):
        calibration.fidelity_names(tmp_path, 42, 6, 5)

    samples = calibration.fidelity_samples(tmp_path, {"seed": 42, "offset": 2, "samples": 5})
    reds = [sample[256, 256, 0] * calibration.STD[0] + calibration.MEAN[0] for sample in samples]
    np.testing.assert_allclose(reds, [20 * names.index(name) for name in expected[2:7]], atol=2)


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


@pytest.fixture
def afe_defines(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the AFE configuration builders with readable values, so a test sees what reaches quantize()."""
    defines = sys.modules["afe.apis.defines"]
    monkeypatch.setattr(defines, "QuantizationParams", lambda **values: values)
    monkeypatch.setattr(defines, "HistogramMSEMethod", lambda bins: ("histogram_mse", bins))
    monkeypatch.setattr(defines, "SkipCalibration", lambda: "skip")
    monkeypatch.setattr(defines, "BiasCorrectionType", SimpleNamespace(REGULAR="regular"))
    monkeypatch.setattr(defines, "bfloat16_scheme", lambda: "bfloat16")
    monkeypatch.setattr(defines, "quantization_scheme", lambda **values: ("int", values))


@pytest.mark.parametrize("profile_id", ["w16a16", "w8a8"])
def test_each_declared_build_profile_has_its_quantization(
    load_script: Callable[[str], ModuleType], afe_defines: None, profile_id: str
) -> None:
    recipe = load_script("compile")
    quantize = load_script("quantize")
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)

    config = quantize.quantization_config(parameters)

    # Only INT8 activations calibrate. BF16 uses the SDK's skip-calibration path.
    if profile_id == "w16a16":
        assert config == {
            "calibration_method": "skip",
            "activation_quantization_scheme": "bfloat16",
            "weight_quantization_scheme": "bfloat16",
        }
        assert "calibration_samples" not in parameters
    else:
        assert config == {
            "calibration_method": ("histogram_mse", 2048),
            "activation_quantization_scheme": ("int", {"asymmetric": True, "per_channel": False, "bits": 8}),
            "weight_quantization_scheme": ("int", {"asymmetric": False, "per_channel": True, "bits": 8}),
            "biascorr_type": "regular",
        }
        assert parameters["calibration_samples"] == 20


def test_quantization_rejects_an_undeclared_precision(
    load_script: Callable[[str], ModuleType], afe_defines: None
) -> None:
    quantize = load_script("quantize")

    with pytest.raises(ValueError, match="unsupported precision: w8a16"):
        quantize.quantization_config({"precision": "w8a16"})


@pytest.mark.parametrize("profile_id", ["w16a16", "w8a8"])
def test_compile_model_quantizes_and_compiles_the_converted_graph(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
    afe_defines: None,
    profile_id: str,
) -> None:
    recipe = load_script("compile")
    source = tmp_path / "model.onnx"
    source.write_bytes(b"onnx")
    dataset = tmp_path / "ade20k.tgz" if profile_id == "w8a8" else None
    seen: dict[str, Any] = {}

    class Loaded:
        def quantize(self, **options: Any) -> Loaded:
            seen["quantize"] = options
            return self

        def compile(self, *, output_path: str, **options: Any) -> None:
            seen["compile"] = options
            (Path(output_path) / f"{seen['quantize']['model_name']}_mpk.tar.gz").write_bytes(b"mpk")

    def importer(path: str, **options: Any) -> str:
        seen["graph"], seen["importer"] = Path(path), options
        return "importer"

    audited = []
    monkeypatch.setattr(recipe, "onnx_source", importer)
    monkeypatch.setattr(recipe, "load_model", lambda imported, target: Loaded())
    monkeypatch.setattr(recipe, "prepare_calibration_data", lambda path, count: (path, count))
    monkeypatch.setattr(recipe, "InputName", str)
    monkeypatch.setattr(recipe, "DataGenerator", dict)
    monkeypatch.setattr(recipe, "convert_data_generator_to_iterable", lambda generator: generator)
    monkeypatch.setattr(
        recipe, "audit_float32_single_mla_mpk", lambda *arguments, **options: audited.append((arguments[1:], options))
    )

    archive, _ = recipe.compile_model(source, tmp_path / "build", profile_id, dataset)

    assert archive == tmp_path / f"build/model/fcn_hrnet_w18_{profile_id}_mpk.tar.gz"
    assert archive.read_bytes() == b"mpk"
    # The compiler reads the converted graph, which surgery.py already cut at the decode head's logits.
    assert seen["graph"] == source
    assert seen["importer"] == {"shape_dict": {"image": (1, 3, 512, 512)}, "layout": "NCHW"}
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, "model")
    assert seen["quantize"]["quantization_config"] == load_script("quantize").quantization_config(parameters)
    assert seen["quantize"]["calibration_data"] == (None if dataset is None else {"image": (dataset, 20)})
    assert {key: seen["compile"][key] for key in ("batch_size", "compress", "tessellate_parameters")} == {
        "batch_size": 1,
        "compress": True,
        "tessellate_parameters": None,
    }
    assert seen["compile"]["l2_caching_mode"] is recipe.L2CachingMode.NONE
    kernel = "dequantization_transform" if profile_id == "w8a8" else "cast_transform"
    assert audited == [(({"image": [1, 3, 512, 512]}, [[1, 150, 128, 128]]), {"output_kernel": kernel})]


def test_the_int8_build_requires_the_calibration_dataset(
    tmp_path: Path, load_script: Callable[[str], ModuleType], afe_defines: None
) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValueError, match="w8a8 requires --dataset"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", None)
    assert not (tmp_path / "out").exists()


def test_logits_come_back_in_onnx_order(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")
    logits = np.random.RandomState(0).normal(size=recipe.OUTPUT_SHAPE)

    np.testing.assert_array_equal(recipe.logits_to_nchw([logits.transpose(0, 2, 3, 1)]), logits)
    np.testing.assert_array_equal(recipe.logits_to_nchw([logits]), logits)
    with pytest.raises(RuntimeError, match="unexpected logits shape"):
        recipe.logits_to_nchw([logits[:, :, :64]])


def test_fidelity_compares_the_quantized_logits_with_the_converted_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    values = [1.0, 2.0]
    samples = [np.full((512, 512, 3), value, np.float32) for value in values]
    onnx_inputs, sessions = [], []

    class Session:
        def __init__(self, path: str, providers: list[str]) -> None:
            sessions.append(path)

        def run(self, outputs: None, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            onnx_inputs.append(feeds["image"].shape)
            return [np.full(recipe.OUTPUT_SHAPE, feeds["image"][0, 0, 0, 0], np.float32)]

    def channels_last_logits(value: float) -> np.ndarray:
        logits = np.full((1, 128, 128, 150), value, np.float32)
        logits[..., -1] += 1
        return logits

    candidate = MagicMock()
    # The compiler returns the logits channels-last. Each image's last class comes back 1 too high.
    candidate.execute.side_effect = [[channels_last_logits(value)] for value in values]
    monkeypatch.setattr(recipe, "ort", MagicMock(InferenceSession=Session))

    report = recipe.measure_fidelity(tmp_path / "model.onnx", candidate, samples, "w8a8", tmp_path)

    # The reference is the converted graph itself, which ends at the same logits as the compiled graph.
    assert sessions == [str(tmp_path / "model.onnx")]
    assert onnx_inputs == [(1, 3, 512, 512)] * 2
    assert (report["model_id"], report["build_profile_id"], report["samples"]) == (recipe.MODEL_ID, "w8a8", 2)
    (metric,) = report["metrics"]
    assert metric["name"] == "logits"
    assert metric["max_absolute_error"] == 1.0
    assert metric["mean_absolute_error"] == pytest.approx(1 / 150)
    assert json.loads((tmp_path / "fidelity.json").read_text(encoding="utf-8")) == report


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


def test_surgery_cuts_the_final_resize_and_returns_the_head_logits(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")

    cut = onnx.load(surgery.prepare_model(_export_like(tmp_path / "export.onnx"), tmp_path / "graph"))

    assert [node.op_type for node in cut.graph.node] == ["Conv"]
    assert [node.output[0] for node in cut.graph.node] == ["logits"]
    assert [initializer.name for initializer in cut.graph.initializer] == ["weight"]
    shapes = {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in cut.graph.output}
    assert shapes == {"logits": [1, 150, 128, 128]}


def test_surgery_rejects_logits_that_a_final_resize_does_not_produce(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")

    with pytest.raises(ValueError, match="the logits do not come from one Resize"):
        surgery.prepare_model(_export_like(tmp_path / "export.onnx", last="Relu"), tmp_path / "graph")


def test_compiled_build_holds_one_audited_mpk_and_its_declared_fidelity(
    compiled: Path, model_dir: Path, build_profile: str
) -> None:
    archives = sorted((compiled / "model").glob("*_mpk.tar.gz"))
    declared = load_metadata(model_dir)["numerical_fidelity"]
    fidelity = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))
    kernel = "dequantization_transform" if build_profile == "w8a8" else "cast_transform"

    assert [archive.name for archive in archives] == [f"{model_dir.name}_{build_profile}_mpk.tar.gz"]
    audit_float32_single_mla_mpk(archives[0], {"image": [1, 3, 512, 512]}, [[1, 150, 128, 128]], output_kernel=kernel)
    assert (fidelity["model_id"], fidelity["build_profile_id"], fidelity["status"]) == (
        model_dir.name,
        build_profile,
        declared["status"],
    )
    assert fidelity["dataset"] == {key: declared["dataset"][key] for key in ("id", "variant", "sha256")}
    assert (fidelity["selection"], fidelity["samples"]) == (declared["selection"], declared["selection"]["samples"])
    assert [metric["name"] for metric in fidelity["metrics"]] == declared["outputs"]
