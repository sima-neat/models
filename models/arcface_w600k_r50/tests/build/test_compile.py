from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.errors import ValidationError
from model_registry.model import load_model as load_metadata

OPSET = onnx_opset_version()


def _png(image: np.ndarray) -> bytes:
    from PIL import Image

    stream = io.BytesIO()
    Image.fromarray(image).save(stream, format="PNG")
    return stream.getvalue()


def test_preprocessing_scales_an_aligned_crop_to_minus_one_to_one(load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("PIL")
    calibration = load_script("calibration")
    crop = np.zeros((112, 112, 3), np.uint8)
    crop[..., 0] = 255
    crop[..., 1] = 127

    result = calibration.preprocess_image(_png(crop))

    assert result.shape == (112, 112, 3) and result.dtype == np.float32
    np.testing.assert_allclose(result[56, 56], [1.0, 127 / 127.5 - 1, -1.0], atol=1e-6)


def test_preprocessing_rejects_a_crop_of_another_size(load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("PIL")
    calibration = load_script("calibration")

    with pytest.raises(ValueError, match="expected a 112x112 aligned face crop, found 128x128"):
        calibration.preprocess_image(_png(np.zeros((128, 128, 3), np.uint8)))


def test_calibration_draws_a_seeded_sample_of_the_crops(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    pytest.importorskip("PIL")
    calibration = load_script("calibration")
    for index in range(6):
        (tmp_path / "cal").mkdir(exist_ok=True)
        (tmp_path / "cal" / f"face_{index}.png").write_bytes(_png(np.full((112, 112, 3), index * 40, np.uint8)))
    (tmp_path / "cal" / "notes.txt").write_text("not an image")

    samples = calibration.calibration_samples(tmp_path, 4)

    assert samples.shape == (4, 112, 112, 3) and samples.dtype == np.float32
    np.testing.assert_array_equal(samples, calibration.calibration_samples(tmp_path, 4))
    assert len({float(sample[0, 0, 0]) for sample in samples}) == 4
    with pytest.raises(ValueError, match="requires 7 face crops"):
        calibration.calibration_samples(tmp_path, 7)


def _pack_graph(batch: int | str = "batch", output_size: int = 512) -> onnx.ModelProto:
    """A Gemm over the flattened input, named as the pack's export names its tensors."""
    helper = onnx.helper
    weight = onnx.numpy_helper.from_array(np.zeros((output_size, 3 * 112 * 112), np.float32), "fc.weight")
    nodes = [
        helper.make_node("Flatten", ["input.1", ], ["681"], axis=1),
        helper.make_node("Gemm", ["681", "fc.weight"], ["683"], transB=1),
    ]  # fmt: skip
    graph = helper.make_graph(
        nodes,
        "fixture",
        [helper.make_tensor_value_info("input.1", onnx.TensorProto.FLOAT, [batch, 3, 112, 112])],
        [helper.make_tensor_value_info("683", onnx.TensorProto.FLOAT, [1, output_size])],
        [weight],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])


def test_surgery_names_the_interface_and_fixes_the_batch(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    source = tmp_path / "source.onnx"
    onnx.save(_pack_graph(), source)

    prepared = onnx.load(surgery.prepare_model(source, tmp_path / "out"))

    shapes = {
        value.name: [dimension.dim_value for dimension in value.type.tensor_type.shape.dim]
        for value in [*prepared.graph.input, *prepared.graph.output]
    }
    assert shapes == {surgery.INPUT: surgery.INPUT_SHAPE, surgery.OUTPUT: surgery.OUTPUT_SHAPE}
    assert shapes == {"image": [1, 3, 112, 112], "embedding": [1, 512]}
    assert [node.op_type for node in prepared.graph.node] == ["Flatten", "Gemm"]
    assert prepared.graph.node[0].input[0] == "image" and prepared.graph.node[-1].output[0] == "embedding"


@pytest.mark.parametrize(
    ("batch", "output_size", "message"), [(2, 512, r"input.1 has shape"), ("batch", 256, r"683 has shape")]
)
def test_surgery_rejects_another_interface(
    tmp_path: Path, load_script: Callable[[str], ModuleType], batch: int | str, output_size: int, message: str
) -> None:
    surgery = load_script("surgery")
    source = tmp_path / "source.onnx"
    onnx.save(_pack_graph(batch, output_size), source)

    with pytest.raises(ValueError, match=message):
        surgery.prepare_model(source, tmp_path / "out")


def _mpk_manifest(compile_module: ModuleType) -> dict:
    return {
        "input_nodes": [{"name": "image", "size": 1 * 3 * 112 * 112 * 4}],
        "plugins": [
            {"sequence": 0, "processor": "EV74", "config_params": {"kernel": "quantize"}},
            {"sequence": 1, "processor": "MLA", "config_params": {}},
            {
                "sequence": 2,
                "processor": "EV74",
                "config_params": {"kernel": "pass_through"},
                "output_nodes": [{"size": size} for size in compile_module.OUTPUT_BYTES],
            },
        ],
    }


@pytest.mark.parametrize("case", ["valid", "bf16_cast", "output", "kernel", "input", "two_mla", "host"])
def test_mpk_audit_requires_one_mla_segment_and_the_declared_interface(
    tmp_path: Path, case: str, load_script: Callable[[str], ModuleType], write_mpk: Callable[..., Path]
) -> None:
    compile_module = load_script("compile")
    manifest = _mpk_manifest(compile_module)
    plugins = manifest["plugins"]
    if case == "bf16_cast":
        plugins[-1]["config_params"]["kernel"] = "cast_transform"
    elif case == "output":
        plugins[-1]["output_nodes"][0]["size"] = 256 * 4
    elif case == "kernel":
        plugins[-1]["config_params"]["kernel"] = "slice_transform"
    elif case == "input":
        manifest["input_nodes"][0]["name"] = "input.1"
    elif case == "two_mla":
        plugins.insert(2, {"sequence": 1, "processor": "MLA", "config_params": {}})
    elif case == "host":
        plugins.insert(2, {"sequence": 1, "processor": "A65", "config_params": {}})
    archive = write_mpk(tmp_path / "model_mpk.tar.gz", manifest)

    if case in {"valid", "bf16_cast"}:
        compile_module.audit_mpk(archive)
    else:
        with pytest.raises(RuntimeError, match="MPK"):
            compile_module.audit_mpk(archive)


@pytest.mark.parametrize("profile_id", ["w16a16", "w8a16"])
def test_compile_reads_the_declared_build_parameters(load_script: Callable[[str], ModuleType], profile_id: str) -> None:
    recipe = load_script("compile")

    assert recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID) == {"precision": profile_id}


def test_compile_rejects_an_undeclared_build_profile(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValidationError, match="unknown build profile: w32a32"):
        recipe.component_parameters(recipe.MODEL_DIR, "w32a32", recipe.COMPONENT_ID)


def test_model_preserves_compilation_and_license_settings(model_dir: Path) -> None:
    model = load_metadata(model_dir)
    assert model["components"][0]["interface"]["format"] == "onnx"
    assert model["license"]["spdx"] == "LicenseRef-InsightFace-Noncommercial-Research"
    assert model["license"]["redistribution"] == "restricted"
    # No download, so no license resource; the w8a8 build waits for a calibration dataset.
    assert "resources" not in model
    assert [profile["id"] for profile in model["build_profiles"]] == ["w16a16", "w8a16"]


@pytest.mark.parametrize(
    ("precision", "calibrates", "per_token"), [("w8a8", True, False), ("w8a16", False, True), ("w16a16", False, False)]
)
def test_quantization_calibrates_only_int8_activations(
    load_script: Callable[[str], ModuleType], precision: str, calibrates: bool, per_token: bool
) -> None:
    recipe = load_script("compile")

    recipe._quantization(precision, 2048 if calibrates else None)

    arguments = recipe.QuantizationParams.call_args.kwargs
    calibration = recipe.HistogramMSEMethod.return_value if calibrates else recipe.SkipCalibration.return_value
    assert arguments["calibration_method"] is calibration
    assert arguments.get("per_token_quant", False) is per_token
    if calibrates:
        recipe.HistogramMSEMethod.assert_called_once_with(2048)


@pytest.mark.parametrize("precision", ["w16a16", "w8a16", "w8a8"])
def test_only_the_int8_build_quantizes_with_calibration_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], precision: str
) -> None:
    recipe = load_script("compile")
    parameters = {"precision": precision}
    if precision == "w8a8":
        parameters |= {"calibration_bins": 2048, "calibration_samples": 2}
    monkeypatch.setattr(recipe, "component_parameters", lambda model_dir, profile_id, component_id: parameters)
    monkeypatch.setattr(
        recipe, "calibration_samples", lambda dataset, count: np.zeros((count, 112, 112, 3), np.float32)
    )
    monkeypatch.setattr(recipe, "prepare_model", lambda source, output_dir: output_dir / "named.onnx")

    with pytest.raises(RuntimeError, match="expected one MPK"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", precision, tmp_path / "lfw-cal")

    data = recipe.load_model.return_value.quantize.call_args.kwargs["calibration_data"]
    if precision == "w8a8":
        assert data is recipe.convert_data_generator_to_iterable.return_value
    else:
        assert data is None


def test_int8_build_requires_a_calibration_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    parameters = {"precision": "w8a8", "calibration_bins": 2048, "calibration_samples": 2}
    monkeypatch.setattr(recipe, "component_parameters", lambda model_dir, profile_id, component_id: parameters)

    with pytest.raises(ValueError, match="requires --dataset"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", None)
