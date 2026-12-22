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

import numpy as np
import pytest
from model_registry.errors import ValidationError
from model_registry.model import load_model as load_metadata
from model_utils.compile import audit_float32_single_mla_mpk


def _png(width: int, height: int, colour: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    """The PNG bytes of a solid RGB image."""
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


@pytest.mark.parametrize(
    ("width", "height", "expected"), [(1024, 768, (640, 480, 0, 80)), (300, 401, (479, 640, 80, 0))]
)
def test_letterbox_centres_the_image_and_pads_with_zeros(
    load_script: Callable[[str], ModuleType], width: int, height: int, expected: tuple[int, int, int, int]
) -> None:
    calibration = load_script("calibration")
    resized_width, resized_height, left, top = expected

    image = calibration.preprocess_image(_png(width, height, (120, 80, 40)))

    assert (image.shape, image.dtype) == ((640, 640, 3), np.float32)
    # BGR pixel values in [0, 255], unnormalized: the PNG's RGB (120, 80, 40) colour comes back in BGR order.
    np.testing.assert_array_equal(image[top + resized_height // 2, left + resized_width // 2], [40, 80, 120])
    assert (image[:top] == 0).all() and (image[:, :left] == 0).all()
    assert (image[top + resized_height :] == 0).all() and (image[:, left + resized_width :] == 0).all()


def test_calibration_and_fidelity_draw_disjoint_training_images(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    names = [f"wider-face-cal/WIDER_train/images/0--Parade/0_Parade_{index}.jpg" for index in range(10)]
    files = {name: _png(64, 48) for name in names}
    files["wider-face-cal/WIDER_val/images/0--Parade/0_Parade_val.jpg"] = _png(64, 48)
    archive = _write_archive(tmp_path / "wider.tgz", files)
    expected = sorted(names)
    random.Random(42).shuffle(expected)

    assert calibration.calibration_names(archive, 4) == expected[:4]
    assert calibration.fidelity_names(archive, 42, 4, 3) == expected[4:7]
    samples = calibration.prepare_calibration_data(archive, 4)
    assert (samples.shape, samples.dtype) == ((4, 640, 640, 3), np.float32)
    fidelity = calibration.fidelity_samples(archive, {"seed": 42, "offset": 4, "samples": 3})
    assert [sample.shape for sample in fidelity] == [(640, 640, 3)] * 3
    with pytest.raises(ValueError, match="cannot select 11 calibration images from 10"):
        calibration.calibration_names(archive, 11)
    with pytest.raises(ValueError, match="needs 11 images"):
        calibration.fidelity_names(archive, 42, 8, 3)


def test_fidelity_images_follow_every_calibration_image(
    model_dir: Path, load_script: Callable[[str], ModuleType]
) -> None:
    """Fidelity and calibration shuffle with one seed, so images past every calibration draw never calibrate."""
    calibration = load_script("calibration")
    metadata = load_metadata(model_dir)
    selection = metadata["numerical_fidelity"]["selection"]
    calibrated = [
        int(component["parameters"]["calibration_samples"])
        for profile in metadata["build_profiles"]
        for component in profile["components"]
        if "calibration_samples" in component["parameters"]
    ]

    assert selection["seed"] == calibration.CALIBRATION_SEED
    assert selection["offset"] >= max(calibrated)


def test_the_inference_class_decodes_the_heads_surgery_cuts(load_script: Callable[[str], ModuleType]) -> None:
    surgery, model = load_script("surgery"), load_script("inference").YunetS

    assert (model.INPUT_SIZE, model.STRIDES, model.HEADS) == (surgery.IMAGE_SIZE, surgery.STRIDES, surgery.HEADS)
    assert [f"{head}_{stride}" for head in model.HEADS for stride in model.STRIDES] == surgery.OUTPUTS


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
    monkeypatch.setattr(defines, "HistogramMSEMethod", lambda bins: ("histogram_mse", bins))
    monkeypatch.setattr(defines, "BiasCorrectionType", SimpleNamespace(REGULAR="regular"))
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)

    config = quantize.quantization_config(parameters)

    int8 = profile_id == "w8a8"
    assert ("calibration_samples" in parameters) == int8
    assert config.calibration_method == (("histogram_mse", 2048) if int8 else "skip")
    assert getattr(config, "biascorr_type", None) == ("regular" if int8 else None)
    assert config.activation_quantization_scheme == (
        {"asymmetric": True, "per_channel": False, "bits": 8} if int8 else "bf16"
    )
    assert config.weight_quantization_scheme == (
        {"asymmetric": False, "per_channel": True, "bits": 8} if int8 else "bf16"
    )


def test_quantization_rejects_an_undeclared_precision(load_script: Callable[[str], ModuleType]) -> None:
    with pytest.raises(ValueError, match="unsupported precision 'w4a8'"):
        load_script("quantize").quantization_config({"precision": "w4a8"})


def _mpk_manifest(surgery: ModuleType) -> dict:
    """The manifest layout of CI's builds: EV74, the network on the MLA, and the 12 head maps passed through."""
    return {
        "input_nodes": [{"name": surgery.INPUT, "size": 1 * 3 * 640 * 640 * 4}],
        "plugins": [
            {"sequence": 1, "processor": "EV74"},
            {"sequence": 2, "processor": "MLA"},
            {
                "sequence": 3,
                "processor": "EV74",
                "config_params": {"kernel": "pass_through"},
                "output_nodes": [{"size": int(np.prod(surgery.OUTPUT_SHAPES[name])) * 4} for name in surgery.OUTPUTS],
            },
        ],
    }


def _stub_compiler(recipe: ModuleType, monkeypatch: pytest.MonkeyPatch, files: dict[str, bytes]) -> dict[str, Any]:
    """Replace the AFE calls of compile_model with stand-ins that write an MPK holding these files."""
    seen: dict[str, Any] = {}

    class Quantized:
        def compile(self, *, output_path, **options):
            seen["compile"] = options
            Path(output_path).mkdir(parents=True)
            _write_archive(Path(output_path) / f"{seen['quantize']['model_name']}_mpk.tar.gz", files)

    class Loaded:
        def quantize(self, **options):
            seen["quantize"] = options
            return Quantized()

    def importer(path, shape_dict, layout):
        seen["importer"] = (path, shape_dict, layout)
        return "importer"

    monkeypatch.setattr(recipe, "onnx_source", importer)
    monkeypatch.setattr(recipe, "load_model", lambda imported, target: Loaded())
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
    recipe, surgery = load_script("compile"), load_script("surgery")
    files = {"model.elf": b"elf", "model_mpk.json": json.dumps(_mpk_manifest(surgery)).encode()}
    seen = _stub_compiler(recipe, monkeypatch, files)
    source = tmp_path / "model.onnx"
    dataset = tmp_path / "wider.tgz" if profile_id == "w8a8" else None

    archive, _ = recipe.compile_model(source, tmp_path / "build", profile_id, dataset)

    # The compiler imports the converted graph, and only INT8 activations calibrate, on 20 images.
    assert seen["importer"] == (str(source), {"input": (1, 3, 640, 640)}, "NCHW")
    assert seen["quantize"]["quantization_config"] == ("config", profile_id)
    assert seen["quantize"]["calibration_data"] == (None if dataset is None else {"input": (dataset, 20)})
    assert seen["compile"]["batch_size"] == 1
    # Only the audited MPK reaches the component directory.
    assert archive == tmp_path / f"build/model/yunet_s_{profile_id}_mpk.tar.gz"
    assert [path.name for path in archive.parent.iterdir()] == [archive.name]


def test_a_build_whose_mpk_fails_the_audit_publishes_no_mpk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe, surgery = load_script("compile"), load_script("surgery")
    manifest = _mpk_manifest(surgery)
    # cls_8 and kps_8 swapped: the sizes no longer follow the 12 heads' order.
    outputs = manifest["plugins"][-1]["output_nodes"]
    outputs[0], outputs[9] = outputs[9], outputs[0]
    _stub_compiler(recipe, monkeypatch, {"model.elf": b"elf", "model_mpk.json": json.dumps(manifest).encode()})

    with pytest.raises(RuntimeError):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "build", "w16a16", None)
    assert not list((tmp_path / "build/model").glob("*_mpk.tar.gz"))


def test_an_int8_build_without_a_calibration_dataset_stops_before_any_output(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValueError, match="w8a8 requires --dataset"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "build", "w8a8", None)
    assert not (tmp_path / "build").exists()


def test_fidelity_pairs_each_head_map_with_the_converted_onnx_in_output_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe, surgery = load_script("compile"), load_script("surgery")
    samples = [np.full((640, 640, 3), value, np.float32) for value in (1.0, 2.0)]
    onnx_inputs = []

    class Session:
        def run(self, outputs: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            onnx_inputs.append(feeds[surgery.INPUT].shape)
            value = feeds[surgery.INPUT][0, 0, 0, 0]
            # Each head map holds its sample's value plus its output index, so a swapped cls and obj pair shows.
            return [np.full(surgery.OUTPUT_SHAPES[name], value + index) for index, name in enumerate(outputs)]

    def channels_last(value: float) -> list[np.ndarray]:
        maps = []
        for index, name in enumerate(surgery.OUTPUTS):
            batch, channels, height, width = surgery.OUTPUT_SHAPES[name]
            # The compiler returns each head map channels-last. kps_32 comes back 1 too high.
            maps.append(np.full((batch, height, width, channels), value + index + (name == "kps_32"), np.float32))
        return maps

    candidate = SimpleNamespace(execute=lambda inputs, use_jax: channels_last(next(iter(inputs.values()))[0, 0, 0, 0]))
    reports = []
    monkeypatch.setattr(recipe, "fidelity_samples", lambda dataset, selection: samples)
    monkeypatch.setattr(recipe, "open_session", lambda path: Session())
    monkeypatch.setattr(recipe, "InputName", str)
    monkeypatch.setattr(recipe, "write_fidelity_report", lambda *arguments, **options: reports.append(arguments))

    recipe.measure_fidelity(tmp_path / "model.onnx", candidate, tmp_path / "wider", "w8a8", tmp_path)

    ((model_dir, profile_id, compared, output_dir),) = reports
    assert (model_dir, profile_id, output_dir) == (recipe.MODEL_DIR, "w8a8", tmp_path)
    assert onnx_inputs == [(1, 3, 640, 640)] * 2
    assert [list(pairs) for pairs in compared] == [load_metadata(recipe.MODEL_DIR)["numerical_fidelity"]["outputs"]] * 2
    for pairs in compared:
        for name, (expected, actual) in pairs.items():
            assert expected.shape == actual.shape == tuple(surgery.OUTPUT_SHAPES[name])
            np.testing.assert_array_equal(actual - expected, 1.0 if name == "kps_32" else 0.0)


def test_compiled_build_runs_on_one_mla_stage_and_reports_every_head_map(
    compiled: Path, model_dir: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    (archive,) = (compiled / "model").glob("*_mpk.tar.gz")
    audit_float32_single_mla_mpk(
        archive, {surgery.INPUT: surgery.INPUT_SHAPE}, [surgery.OUTPUT_SHAPES[name] for name in surgery.OUTPUTS]
    )

    declared = load_metadata(model_dir)["numerical_fidelity"]
    fidelity = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))
    assert (fidelity["model_id"], fidelity["build_profile_id"], fidelity["status"]) == (
        model_dir.name,
        build_profile,
        declared["status"],
    )
    assert (fidelity["selection"], fidelity["samples"]) == (declared["selection"], declared["selection"]["samples"])
    assert [metric["name"] for metric in fidelity["metrics"]] == declared["outputs"] == surgery.OUTPUTS
