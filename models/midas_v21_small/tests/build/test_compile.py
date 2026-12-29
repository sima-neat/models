from __future__ import annotations

import io
import json
import random
import re
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model as load_metadata
from model_utils.compile import audit_float32_single_mla_mpk
from onnx import numpy_helper

OPSET = onnx_opset_version()

# CI, with w8a8 calibrated on 20 samples, measured cosine 0.99994 (w16a16) and 0.99878 (w8a8) against the converted
# ONNX on the 5 fidelity samples. Keep margin for compiler rounding.
FIDELITY_MIN_COSINE = {"w16a16": 0.9995, "w8a8": 0.995}


def _image(width: int, height: int, colour: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    import cv2

    image = np.zeros((height, width, 3), np.uint8)
    image[:] = colour[::-1]  # OpenCV writes BGR.
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def _write_archive(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


def test_preprocessing_stretches_to_256x256_and_normalizes_with_imagenet_statistics(
    load_script: Callable[[str], ModuleType],
) -> None:
    calibration = load_script("calibration")

    result = calibration.preprocess_image(_image(640, 480))

    assert (calibration.HEIGHT, calibration.WIDTH) == (256, 256)
    assert result.shape == (256, 256, 3) and result.dtype == np.float32
    np.testing.assert_allclose(calibration.MEAN, [0.485, 0.456, 0.406])
    np.testing.assert_allclose(calibration.STD, [0.229, 0.224, 0.225])
    red = (np.asarray([1, 0, 0], np.float32) - calibration.MEAN) / calibration.STD
    np.testing.assert_allclose(result[128, 128], red, atol=1e-5)


def test_preprocessing_does_not_keep_the_aspect_ratio(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    import cv2

    # A 640x480 frame, red above blue: stretched to 256x256, the boundary stays halfway down.
    image = np.zeros((480, 640, 3), np.uint8)
    image[:240] = (0, 0, 255)
    image[240:] = (255, 0, 0)
    ok, encoded = cv2.imencode(".png", image)
    assert ok

    result = calibration.preprocess_image(encoded.tobytes())

    red = (np.asarray([1, 0, 0], np.float32) - calibration.MEAN) / calibration.STD
    blue = (np.asarray([0, 0, 1], np.float32) - calibration.MEAN) / calibration.STD
    np.testing.assert_allclose(result[120, 0], red, atol=1e-5)
    np.testing.assert_allclose(result[136, 255], blue, atol=1e-5)


def test_calibration_takes_a_seeded_sample_of_the_cal_images(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    files = {f"nyu_depth_v2/cal/rgb_{index:05d}.jpg": _image(64, 48) for index in range(6, 0, -1)}
    files["nyu_depth_v2/annotations/depth_cal/sync_depth_00002.png"] = b"depth"
    files["nyu_depth_v2/cal.txt"] = b"00001\n00002\n"
    archive = _write_archive(tmp_path / "cal.tgz", files)

    names = calibration.calibration_names(archive, 4)

    # random.Random(42).sample over the six names in sorted order, whatever the archive order.
    assert [int(Path(name).stem.removeprefix("rgb_")) for name in names] == [6, 1, 5, 3]
    samples = calibration.prepare_calibration_data(archive, 4)
    assert samples.shape == (4, 256, 256, 3) and samples.dtype == np.float32
    with pytest.raises(ValueError, match="calibration requires 7 images"):
        calibration.prepare_calibration_data(archive, 7)


def test_fidelity_selection_is_the_declared_seeded_sample(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    names = [f"nyu_depth_v2/cal/rgb_{index:05d}.jpg" for index in range(10)]
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    expected = sorted(names)
    random.Random(42).shuffle(expected)

    assert calibration.fidelity_names(tmp_path, 42, 2, 5) == expected[2:7]
    with pytest.raises(ValueError, match="needs 11 images"):
        calibration.fidelity_names(tmp_path, 42, 1, 10)


def test_the_benchmarks_read_the_directory_the_runners_pass(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    """The runners look through the archive's one top-level directory, so the split sits directly under --dataset."""
    accuracy_args = ["--mpk", "model=m.tar.gz", "--dataset", f"nyu-depth-v2-val={tmp_path}", "--output", str(tmp_path)]
    perf_args = ["--mpk", "m.tar.gz", "--dataset", f"nyu-depth-v2-val={tmp_path}", "--output", str(tmp_path)]

    with pytest.raises(SystemExit, match=re.escape(f"{tmp_path} has no images under test/")):
        load_script("accuracy").main(accuracy_args)
    with pytest.raises(SystemExit, match=re.escape(f"{tmp_path} has no rgb_*.jpg images under test/")):
        load_script("performance").main(perf_args)


@pytest.mark.parametrize("profile_id", ["w16a16", "w8a8"])
def test_compile_reads_each_declared_build_profile(load_script: Callable[[str], ModuleType], profile_id: str) -> None:
    recipe = load_script("compile")
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)

    assert parameters["precision"] == profile_id
    assert parameters["input_shape"] == [1, 3, 256, 256]
    if profile_id == "w8a8":
        assert parameters["calibration_samples"] == 20


@pytest.mark.parametrize("profile_id", ["w16a16", "w8a8"])
def test_only_int8_activations_need_calibration(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch, profile_id: str
) -> None:
    quantize, recipe = load_script("quantize"), load_script("compile")
    defines = sys.modules["afe.apis.defines"]
    monkeypatch.setattr(defines, "QuantizationParams", SimpleNamespace)
    monkeypatch.setattr(defines, "bfloat16_scheme", lambda: "bf16")
    monkeypatch.setattr(defines, "quantization_scheme", lambda **kwargs: kwargs)
    monkeypatch.setattr(defines, "SkipCalibration", lambda: "skip")
    monkeypatch.setattr(defines, "CalibrationMethod", SimpleNamespace(from_str=lambda name: name))
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)

    config = quantize.quantization_config(parameters)

    int8 = profile_id == "w8a8"
    assert config.calibration_method == ("mse" if int8 else "skip")
    assert ("calibration_samples" in parameters) == int8
    assert config.activation_quantization_scheme == (
        {"asymmetric": True, "per_channel": False, "bits": 8} if int8 else "bf16"
    )
    assert config.weight_quantization_scheme == (
        {"asymmetric": False, "per_channel": True, "bits": 8} if int8 else "bf16"
    )


def test_quantization_rejects_an_undeclared_precision(load_script: Callable[[str], ModuleType]) -> None:
    with pytest.raises(ValueError, match="unsupported precision 'w4a8'"):
        load_script("quantize").quantization_config({"precision": "w4a8"})


def _mpk_manifest(profile_id: str) -> dict:
    """The manifest layout of CI's builds: a transform on EV74, the network on the MLA, and a transform back."""
    kernels = {
        "w8a8": ("quantization_transform", "dequantization_transform"),
        "w16a16": ("cast_transform", "cast_transform"),
    }[profile_id]
    return {
        "input_nodes": [{"name": "pixel_values", "size": 1 * 3 * 256 * 256 * 4}],
        "plugins": [
            {"sequence": 1, "processor": "EV74", "config_params": {"kernel": kernels[0]}},
            {"sequence": 2, "processor": "MLA", "config_params": {}},
            {
                "sequence": 3,
                "processor": "EV74",
                "config_params": {"kernel": kernels[1]},
                "output_nodes": [{"size": 256 * 256 * 4}],
            },
        ],
    }


def _stub_compiler(recipe: ModuleType, monkeypatch: pytest.MonkeyPatch, manifest: dict) -> dict[str, Any]:
    """Replace the AFE calls of compile_model with stand-ins that write an MPK with this manifest."""
    seen: dict[str, Any] = {}

    class Quantized:
        def save(self, *, model_name, output_directory):
            seen["saved"] = (model_name, Path(output_directory))
            (Path(output_directory) / f"{model_name}.sima").write_bytes(b"sima")

    class Saved:
        def compile(self, *, output_path, **options):
            archive = Path(output_path) / f"{seen['quantize']['model_name']}_mpk.tar.gz"
            files = {"model.elf": b"elf", "model_mpk.json": json.dumps(manifest).encode()}
            _write_archive(archive, files)

    class Loaded:
        def quantize(self, **options):
            seen["quantize"] = options
            return Quantized()

    def importer(path, shapes, types):
        seen["importer"] = (path, shapes)
        return "importer"

    monkeypatch.setattr(recipe, "onnx_source", importer)
    monkeypatch.setattr(recipe, "load_model", lambda imported, target: Loaded())
    monkeypatch.setattr(recipe, "AfeModel", SimpleNamespace(load=lambda **options: Saved()))
    monkeypatch.setattr(recipe, "quantization_config", lambda parameters: ("config", parameters["precision"]))
    monkeypatch.setattr(recipe, "prepare_calibration_data", lambda path, count: (path, count))
    monkeypatch.setattr(recipe, "InputName", str)
    monkeypatch.setattr(recipe, "DataGenerator", dict)
    monkeypatch.setattr(recipe, "convert_data_generator_to_iterable", lambda generator: generator)
    return seen


@pytest.mark.parametrize("profile_id", ["w16a16", "w8a8"])
def test_compile_model_quantizes_compiles_and_audits_the_converted_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], profile_id: str
) -> None:
    recipe = load_script("compile")
    seen = _stub_compiler(recipe, monkeypatch, _mpk_manifest(profile_id))
    source = tmp_path / "model.onnx"
    dataset = tmp_path / "nyu.tgz" if profile_id == "w8a8" else None

    archive, _ = recipe.compile_model(source, tmp_path / "build/model", profile_id, dataset)

    # The compiler imports the converted graph, and only INT8 activations calibrate, on 20 images.
    assert seen["importer"] == (str(source), {"pixel_values": (1, 3, 256, 256)})
    assert seen["quantize"]["quantization_config"] == ("config", profile_id)
    assert seen["quantize"]["calibration_data"] == (None if dataset is None else {"pixel_values": (dataset, 20)})
    # Only the audited MPK and the saved model reach the component directory.
    assert archive == tmp_path / f"build/model/midas_v21_small_{profile_id}_mpk.tar.gz"
    assert sorted(path.name for path in archive.parent.iterdir()) == [
        f"midas_v21_small_{profile_id}.sima",
        archive.name,
    ]


@pytest.mark.parametrize("case", ["two_mla", "host", "output_kernel", "input_size", "output_size"])
def test_a_build_whose_mpk_fails_the_audit_publishes_no_mpk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], case: str
) -> None:
    recipe = load_script("compile")
    manifest = _mpk_manifest("w16a16")
    plugins = manifest["plugins"]
    if case == "two_mla":
        plugins.insert(2, {"sequence": 2, "processor": "MLA", "config_params": {}})
    elif case == "host":
        plugins.insert(2, {"sequence": 2, "processor": "A65", "config_params": {}})
    elif case == "output_kernel":
        plugins[-1]["config_params"]["kernel"] = "dequantization_transform"
    elif case == "input_size":
        manifest["input_nodes"][0]["size"] //= 2
    elif case == "output_size":
        plugins[-1]["output_nodes"][0]["size"] //= 2
    _stub_compiler(recipe, monkeypatch, manifest)

    with pytest.raises(RuntimeError, match="MPK"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "build/model", "w16a16", None)
    assert not list((tmp_path / "build/model").glob("*_mpk.tar.gz"))


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"precision": "fp32"}, "unsupported precision 'fp32'"),
        (
            {"precision": "w16a16", "input_name": "pixel_values", "input_shape": [1, 3, 256, 320]},
            "unsupported MiDaS v2.1 Small input shape",
        ),
        (
            {
                "precision": "w8a8",
                "input_name": "pixel_values",
                "input_shape": [1, 3, 256, 256],
                "calibration_samples": 20,
            },
            "w8a8 requires --dataset",
        ),
    ],
)
def test_compile_rejects_an_undeclared_precision_or_input_shape_before_compiling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
    parameters: dict,
    message: str,
) -> None:
    recipe = load_script("compile")
    monkeypatch.setattr(recipe, "component_parameters", lambda model_dir, profile_id, component_id: parameters)

    with pytest.raises(ValueError, match=message):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "model", parameters["precision"], None)
    assert not (tmp_path / "model").exists()


def _upsample_then_project(path: Path, kernel: int = 1) -> Path:
    """A RefineNet-style block: a 2x align-corners bilinear upsample, then a projection convolution."""
    helper = onnx.helper
    rng = np.random.default_rng(0)
    initializers = [
        numpy_helper.from_array(np.asarray([1, 1, 2, 2], np.float32), "scales"),
        numpy_helper.from_array(rng.standard_normal((2, 4, kernel, kernel)).astype(np.float32), "weight"),
        numpy_helper.from_array(rng.standard_normal(2).astype(np.float32), "bias"),
    ]
    nodes = [
        helper.make_node(
            "Resize", ["x", "", "scales"], ["up"], mode="linear", coordinate_transformation_mode="align_corners"
        ),
        helper.make_node("Conv", ["up", "weight", "bias"], ["y"], pads=[kernel // 2] * 4),
    ]
    graph = helper.make_graph(
        nodes,
        "block",
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 4, 5, 6])],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 10, 12])],
        initializers,
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)]), path)
    return path


def test_a_projection_moves_ahead_of_its_upsample_without_changing_the_output(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    from onnx.reference import ReferenceEvaluator

    surgery = load_script("surgery")
    model = onnx.load(_upsample_then_project(tmp_path / "block.onnx"))
    x = np.random.default_rng(1).standard_normal((1, 4, 5, 6)).astype(np.float32)
    expected = ReferenceEvaluator(model).run(None, {"x": x})[0]

    assert surgery.commute_projections(model) == 1

    assert [node.op_type for node in model.graph.node] == ["Conv", "Resize"]
    assert model.graph.node[1].output[0] == "y"
    np.testing.assert_allclose(ReferenceEvaluator(model).run(None, {"x": x})[0], expected, rtol=1e-5, atol=1e-5)


def test_a_wider_convolution_stays_after_its_upsample(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")
    model = onnx.load(_upsample_then_project(tmp_path / "block.onnx", kernel=3))

    assert surgery.commute_projections(model) == 0
    assert [node.op_type for node in model.graph.node] == ["Resize", "Conv"]


def test_the_recipe_moves_exactly_the_four_refinenet_projections(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    surgery = load_script("surgery")
    toy_interface = {"INPUT": "x", "INPUT_SHAPE": (1, 4, 5, 6), "OUTPUT": "y", "OUTPUT_SHAPE": (1, 2, 10, 12)}
    for name, value in toy_interface.items():
        monkeypatch.setattr(surgery, name, value)

    with pytest.raises(ValueError, match="moved 1 projections, expected 4"):
        surgery.prepare_model(_upsample_then_project(tmp_path / "block.onnx"), tmp_path / "prepared")


@pytest.mark.parametrize(
    ("interface", "message"),
    [({}, "input interface"), ({"INPUT": "x", "INPUT_SHAPE": (1, 4, 5, 6)}, "output interface")],
)
def test_the_recipe_rejects_a_source_whose_interface_changed(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    interface: dict,
    message: str,
) -> None:
    surgery = load_script("surgery")
    for name, value in interface.items():
        monkeypatch.setattr(surgery, name, value)

    with pytest.raises(ValueError, match=message):
        surgery.prepare_model(_upsample_then_project(tmp_path / "block.onnx"), tmp_path / "prepared")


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


def test_compiled_build_runs_on_one_mla_stage_and_follows_the_onnx(
    compiled: Path, model_dir: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    (archive,) = (compiled / "model").glob("*_mpk.tar.gz")
    output_kernel = "dequantization_transform" if build_profile == "w8a8" else "cast_transform"
    audit_float32_single_mla_mpk(
        archive, {surgery.INPUT: surgery.INPUT_SHAPE}, [surgery.OUTPUT_SHAPE], output_kernel=output_kernel
    )

    declared = load_metadata(model_dir)["numerical_fidelity"]
    fidelity = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))
    assert (fidelity["model_id"], fidelity["build_profile_id"], fidelity["status"]) == (
        model_dir.name,
        build_profile,
        declared["status"],
    )
    assert fidelity["dataset"] == {key: declared["dataset"][key] for key in ("id", "variant", "sha256")}
    assert (fidelity["selection"], fidelity["samples"]) == (declared["selection"], declared["selection"]["samples"])
    (metric,) = fidelity["metrics"]
    assert [metric["name"]] == declared["outputs"] == [surgery.OUTPUT]
    assert metric["cosine_similarity"] >= FIDELITY_MIN_COSINE[build_profile], metric
