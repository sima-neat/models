from __future__ import annotations

import builtins
import hashlib
import io
import json
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.errors import ValidationError
from model_registry.model import load_model as load_metadata
from PIL import Image

OPSET = onnx_opset_version()
ROOT = Path(__file__).resolve().parents[4]
MODEL_DIR = ROOT / "models" / "rf_detr_seg_small"


def test_preprocessing_produces_normalized_nchw_image(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    image = Image.new("RGB", (16, 8), color=(255, 128, 0))
    content = io.BytesIO()
    image.save(content, format="PNG")

    result = calibration.preprocess_image(content.getvalue())

    assert result.shape == (3, 384, 384)
    assert result.dtype == np.float32
    expected = (np.asarray([1.0, 128 / 255, 0.0], dtype=np.float32) - calibration.MEAN[:, 0, 0]) / calibration.STD[
        :, 0, 0
    ]
    np.testing.assert_allclose(result[:, 0, 0], expected)


def test_surgery_import_does_not_require_onnxruntime(monkeypatch, load_script: Callable[[str], ModuleType]) -> None:
    original_import = builtins.__import__

    def without_runtime(name, *args, **kwargs):
        if name == "onnxruntime":
            raise ModuleNotFoundError(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_runtime)
    assert callable(load_script("surgery").prepare_model)


def test_image_selection_is_seeded_and_disjoint(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    for index in range(8):
        Image.new("RGB", (2, 2), color=(index, index, index)).save(tmp_path / f"{index}.jpg")

    calibration_names = calibration.select_images(tmp_path, seed=42, start=0, count=3)
    fidelity_names = calibration.select_images(tmp_path, seed=42, start=3, count=3)

    assert calibration.select_images(tmp_path, seed=42, start=0, count=6) == calibration_names + fidelity_names
    assert len(fidelity_names) == 3
    with pytest.raises(ValueError, match="8 images, but 9 are required"):
        calibration.select_images(tmp_path, seed=42, start=3, count=6)


def test_afe_layout_converts_only_rank_four_tensors(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    images = np.zeros((2, 3, 5, 7), dtype=np.float32)
    proposals = np.zeros((2, calibration.QUERY_COUNT, 4), dtype=np.float32)

    converted_images = calibration.to_afe_layout(images)
    converted_proposals = calibration.to_afe_layout(proposals)

    assert converted_images.shape == (2, 5, 7, 3)
    assert converted_images.flags.c_contiguous
    assert converted_proposals.shape == proposals.shape
    assert converted_proposals.flags.c_contiguous


def test_calibration_data_is_plain_channels_last_arrays(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    images = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
    proposals = np.ones((2, calibration.QUERY_COUNT, 4), dtype=np.float32)

    data = calibration.prepare_calibration_data({"input": images, "proposals": proposals})

    assert list(data) == ["input", "proposals"]
    assert all(type(batch) is np.ndarray for batch in data.values())
    np.testing.assert_array_equal(data["input"], images.transpose(0, 2, 3, 1))
    np.testing.assert_array_equal(data["proposals"], proposals)


def test_coco_archive_selection_and_webp_decoding(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    image = io.BytesIO()
    Image.new("RGB", (2, 2), color=(64, 128, 192)).save(image, format="WEBP")
    names = [f"coco/cal2017/{index:012d}.webp" for index in range(4)]
    names += [f"coco/cal2017/shard_1/{index:012d}.webp" for index in range(4, 8)]
    # A mixed COCO root's val2017 images are scored, so they never calibrate or measure fidelity; cal2017/ images
    # in nested shards still do.
    scored = [f"coco/val2017/{index:012d}.webp" for index in range(8, 16)]
    selections = []
    for index, members in enumerate((names + scored, list(reversed(names + scored)))):
        dataset = tmp_path / f"coco-{index}.tgz"
        with tarfile.open(dataset, "w:gz") as archive:
            for name in members:
                member = tarfile.TarInfo(name)
                member.size = len(image.getvalue())
                archive.addfile(member, io.BytesIO(image.getvalue()))
        selected = calibration.select_images(dataset, seed=42, start=0, count=3)
        assert set(calibration.select_images(dataset, seed=42, start=0, count=8)) == set(names)
        selections.append(selected)
        assert calibration.load_images(dataset, selected).shape == (3, 3, 384, 384)
    assert selections[0] == selections[1]
    # A validation-only source has no cal2017/, so its nested val2017 images calibrate and measure fidelity.
    validation = tmp_path / "val2017.tar"
    with tarfile.open(validation, "w") as archive:
        for name in scored:
            member = tarfile.TarInfo(name)
            member.size = len(image.getvalue())
            archive.addfile(member, io.BytesIO(image.getvalue()))
    assert set(calibration.select_images(validation, seed=42, start=0, count=8)) == set(scored)


def test_top_proposals_keep_equal_scores_in_order(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    scores = np.asarray([[0.5, 0.9, 0.9, 0.1]], dtype=np.float32)
    boxes = np.arange(16, dtype=np.float32).reshape(1, 4, 4)

    result = calibration.select_top_proposals(scores, boxes, count=3)

    np.testing.assert_array_equal(result, boxes[:, [1, 2, 0]])


def _value(name: str, shape: list[int], dtype: int = onnx.TensorProto.FLOAT) -> onnx.ValueInfoProto:
    return onnx.helper.make_tensor_value_info(name, dtype, shape)


def _model(nodes, inputs, outputs, initializers=()) -> onnx.ModelProto:
    graph = onnx.helper.make_graph(nodes, "fixture", inputs, outputs, list(initializers))
    return onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", OPSET)])


def test_surgery_requires_a_folded_source(load_script: Callable[[str], ModuleType]) -> None:
    surgery_helpers = load_script("utils.surgery_helpers")
    model = _model(
        [onnx.helper.make_node("Shape", ["x"], ["shape"], name="shape")],
        [_value("x", [2])],
        [_value("shape", [1], onnx.TensorProto.INT64)],
    )

    with pytest.raises(ValueError, match="fold it with onnxsim"):
        surgery_helpers.require_folded(model)


@pytest.mark.parametrize("selects", [False, True])
def test_surgery_bypasses_only_noop_masks(selects: bool, load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")
    mask = np.zeros((1, 4), dtype=bool)
    mask[0, 0] = selects
    grid = np.stack(np.meshgrid(np.arange(1), np.arange(3), indexing="ij"), -1).astype(np.int64)
    model = _model(
        [
            onnx.helper.make_node("Where", ["mask", "fill", "x"], ["masked"], name="where"),
            onnx.helper.make_node("ScatterND", ["data", "indices", "u"], ["scattered"], name="scatter"),
            onnx.helper.make_node("Relu", ["masked"], ["y"], name="y"),
            onnx.helper.make_node("Relu", ["scattered"], ["z"], name="z"),
        ],
        [_value("x", [1, 4]), _value("u", [1, 3, 2])],
        [_value("y", [1, 4]), _value("z", [1, 3, 2])],
        [
            onnx.numpy_helper.from_array(mask, "mask"),
            onnx.numpy_helper.from_array(np.zeros((1, 4), dtype=np.float32), "fill"),
            onnx.numpy_helper.from_array(np.zeros((1, 3, 2), dtype=np.float32), "data"),
            onnx.numpy_helper.from_array(grid, "indices"),
        ],
    )
    expected = {"Where": 1, "ScatterND": 1}

    if selects:
        with pytest.raises(ValueError, match="selects elements"):
            surgery.remove_noop_masks(model, expected)
        return
    result = surgery.remove_noop_masks(model, expected)

    assert [(node.op_type, list(node.input)) for node in result.graph.node] == [("Relu", ["x"]), ("Relu", ["u"])]
    assert not result.graph.initializer


def test_surgery_bypasses_identities_and_unused_stacked_layers(load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")
    model = _model(
        [
            onnx.helper.make_node("Unsqueeze", ["a", "axis"], ["stack_a"], name="stack_a"),
            onnx.helper.make_node("Unsqueeze", ["b", "axis"], ["stack_b"], name="stack_b"),
            onnx.helper.make_node("Concat", ["stack_a", "stack_b"], ["stacked"], name="stacked", axis=0),
            onnx.helper.make_node("Gather", ["stacked", "last"], ["selected"], name="selected", axis=0),
            onnx.helper.make_node("Cast", ["a"], ["cast"], name="cast", to=onnx.TensorProto.FLOAT),
            onnx.helper.make_node("Relu", ["selected"], ["y"], name="y"),
            onnx.helper.make_node("Relu", ["cast"], ["z"], name="z"),
        ],
        [_value("a", [1, 2]), _value("b", [1, 2])],
        [_value("y", [1, 2]), _value("z", [1, 2])],
        [
            onnx.numpy_helper.from_array(np.array([0], dtype=np.int64), "axis"),
            onnx.numpy_helper.from_array(np.array(-1, dtype=np.int64), "last"),
        ],
    )

    result = surgery.remove_identities(model, {"Gather": 1, "Cast": 1})

    assert [(node.op_type, list(node.input)) for node in result.graph.node] == [("Relu", ["b"]), ("Relu", ["a"])]


def _attention_block(factor: float) -> onnx.ModelProto:
    rng = np.random.RandomState(0)
    prefix = "/backbone/layer.0/attention"
    return _model(
        [
            onnx.helper.make_node("MatMul", ["x", "wq"], ["q_linear"], name=f"{prefix}/q/MatMul"),
            onnx.helper.make_node("Add", ["bq", "q_linear"], ["q_biased"], name=f"{prefix}/q/Add"),
            onnx.helper.make_node("Reshape", ["q_biased", "heads"], ["q_heads"], name=f"{prefix}/q/Reshape"),
            onnx.helper.make_node("Transpose", ["q_heads"], ["q"], name=f"{prefix}/q/Transpose", perm=[0, 2, 1, 3]),
            onnx.helper.make_node("Reshape", ["x", "heads"], ["k_heads"], name=f"{prefix}/k/Reshape"),
            onnx.helper.make_node("Transpose", ["k_heads"], ["k"], name=f"{prefix}/k/Transpose", perm=[0, 2, 3, 1]),
            onnx.helper.make_node("MatMul", ["q", "k"], ["scores"], name=f"{prefix}/MatMul"),
            onnx.helper.make_node("Mul", ["scores", "scale"], ["scaled"], name=f"{prefix}/Mul"),
            onnx.helper.make_node("Softmax", ["scaled"], ["y"], name=f"{prefix}/Softmax", axis=-1),
        ],
        [_value("x", [1, 4, 8])],
        [_value("y", [1, 2, 4, 4])],
        [
            onnx.numpy_helper.from_array(rng.standard_normal((8, 8)).astype(np.float32), "wq"),
            onnx.numpy_helper.from_array(rng.standard_normal(8).astype(np.float32), "bq"),
            onnx.numpy_helper.from_array(np.array([1, 4, 2, 4], dtype=np.int64), "heads"),
            onnx.numpy_helper.from_array(np.array(factor, dtype=np.float32), "scale"),
        ],
    )


def test_surgery_folds_the_backbone_score_scale_into_q(load_script: Callable[[str], ModuleType]) -> None:
    from onnx.reference import ReferenceEvaluator

    surgery = load_script("surgery")
    model = _attention_block(0.125)
    x = np.random.RandomState(1).standard_normal((1, 4, 8)).astype(np.float32)
    expected = ReferenceEvaluator(model).run(None, {"x": x})[0]

    result = surgery.fold_backbone_score_scale(model, 1)

    assert "Mul" not in {node.op_type for node in result.graph.node}
    np.testing.assert_array_equal(ReferenceEvaluator(result).run(None, {"x": x})[0], expected)


def test_surgery_folds_only_power_of_two_score_scales(load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")

    with pytest.raises(ValueError, match="power-of-two scale"):
        surgery.fold_backbone_score_scale(_attention_block(0.1), 1)


def _window_attention_block() -> onnx.ModelProto:
    """Two windows of three tokens, two heads of four channels, in the backbone's Q/K/V/PV layout."""
    rng = np.random.RandomState(0)
    prefix = "/backbone/layer.0/attention"
    nodes = [onnx.helper.make_node("MatMul", ["x", "wq"], ["q_linear"], name=f"{prefix}/q/MatMul")]
    for name, source, perm in (("q", "q_linear", [0, 2, 1, 3]), ("k", "x", [0, 2, 3, 1]), ("v", "x", [0, 2, 1, 3])):
        nodes += [
            onnx.helper.make_node("Reshape", [source, "heads"], [f"{name}_heads"], name=f"{prefix}/{name}/Reshape"),
            onnx.helper.make_node("Transpose", [f"{name}_heads"], [name], name=f"{prefix}/{name}/Transpose", perm=perm),
        ]
    nodes += [
        onnx.helper.make_node("MatMul", ["q", "k"], ["scores"], name=f"{prefix}/MatMul"),
        onnx.helper.make_node("Mul", ["scores", "scale"], ["scaled"], name=f"{prefix}/Mul"),
        onnx.helper.make_node("Softmax", ["scaled"], ["probabilities"], name=f"{prefix}/Softmax", axis=-1),
        onnx.helper.make_node("MatMul", ["probabilities", "v"], ["context"], name=f"{prefix}/MatMul_1"),
        onnx.helper.make_node("Transpose", ["context"], ["y"], name=f"{prefix}/Transpose", perm=[0, 2, 1, 3]),
    ]
    return _model(
        nodes,
        [_value("x", [2, 3, 8])],
        [_value("y", [2, 3, 2, 4])],
        [
            onnx.numpy_helper.from_array(rng.standard_normal((8, 8)).astype(np.float32), "wq"),
            onnx.numpy_helper.from_array(np.array([2, 3, 2, 4], dtype=np.int64), "heads"),
            onnx.numpy_helper.from_array(np.array(0.5, dtype=np.float32), "scale"),
        ],
    )


def test_surgery_moves_heads_ahead_of_windows_without_changing_attention(
    load_script: Callable[[str], ModuleType],
) -> None:
    from onnx.reference import ReferenceEvaluator

    surgery = load_script("surgery")
    model = _window_attention_block()
    x = np.random.RandomState(1).standard_normal((2, 3, 8)).astype(np.float32)
    expected = ReferenceEvaluator(model).run(None, {"x": x})[0]

    result = surgery.optimize_window_attention(model, 1)

    perms = {
        node.name.rsplit("/", 2)[-2]: list(onnx.helper.get_attribute_value(node.attribute[0]))
        for node in result.graph.node
        if node.op_type == "Transpose"
    }
    assert perms == {"q": [2, 0, 1, 3], "k": [2, 0, 3, 1], "v": [2, 0, 1, 3], "attention": [1, 2, 0, 3]}
    np.testing.assert_allclose(ReferenceEvaluator(result).run(None, {"x": x})[0], expected, rtol=1e-6, atol=1e-6)


def test_surgery_requires_every_window_block(load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")

    with pytest.raises(ValueError, match="expected 2 window blocks, found 1"):
        surgery.optimize_window_attention(_window_attention_block(), 2)


def _metadata() -> dict:
    return load_metadata(MODEL_DIR)


@pytest.mark.parametrize(
    ("profile_id", "backbone"),
    [
        ("w8a8_w16a16", {"precision": "w8a8", "calibration_bins": 2048, "calibration_samples": 20}),
        ("w8a16_w16a16", {"precision": "w8a16", "per_token": True}),
        (
            "w8a8_mixed_w16a16",
            {
                "precision": "w8a8",
                "calibration_bins": 2048,
                "calibration_samples": 20,
                "bf16_regions": ["residual", "attention_global", "projector", "head", "outputs"],
            },
        ),
    ],
)
def test_compile_reads_each_declared_build_profile(
    load_script: Callable[[str], ModuleType], profile_id: str, backbone: dict
) -> None:
    compile_module = load_script("compile")

    assert compile_module.component_parameters(MODEL_DIR, profile_id, "backbone") == backbone
    assert compile_module.component_parameters(MODEL_DIR, profile_id, "decoder") == {
        "precision": "w16a16",
        "calibration_bins": 2048,
        "calibration_samples": 20,
    }


def test_compile_rejects_undeclared_settings(load_script: Callable[[str], ModuleType]) -> None:
    quantize = load_script("quantize")

    with pytest.raises(ValidationError, match="unknown build profile: w32a32"):
        load_script("compile").compile_model(
            Path("backbone.onnx"), Path("decoder.onnx"), "w32a32", None, Path("images"), Path("out")
        )
    with pytest.raises(ValueError, match="unsupported precision: int8"):
        quantize.quantization_config({"precision": "int8"})
    with pytest.raises(ValueError, match="W8A8 component must declare calibration_bins"):
        quantize.quantization_config({"precision": "w8a8"})


@pytest.mark.parametrize(
    ("parameters", "calibrates", "per_token"),
    [
        ({"precision": "w8a8", "calibration_bins": 1024, "calibration_samples": 50}, True, False),
        ({"precision": "w8a16", "per_token": True}, False, True),
        # AFE runs the decoder's query sine embedding as an INT8 lookup table even at W16A16.
        ({"precision": "w16a16", "calibration_bins": 2048, "calibration_samples": 50}, True, False),
        ({"precision": "w16a16"}, False, False),
    ],
)
def test_quantization_config_states_calibration_and_per_token_per_precision(
    load_script: Callable[[str], ModuleType], parameters: dict, calibrates: bool, per_token: bool
) -> None:
    defines = _afe_stand_in("afe.apis.defines")

    load_script("quantize").quantization_config(parameters)

    arguments = defines.QuantizationParams.call_args.kwargs
    if calibrates:
        defines.HistogramMSEMethod.assert_called_once_with(parameters["calibration_bins"])
        assert arguments["calibration_method"] is defines.HistogramMSEMethod.return_value
    else:
        assert arguments["calibration_method"] is defines.SkipCalibration.return_value
    assert arguments.get("per_token_quant", False) is per_token


@pytest.mark.parametrize("precision", ["w8a8", "w16a16"])
def test_quantization_config_rejects_per_token_outside_w8a16(
    load_script: Callable[[str], ModuleType], precision: str
) -> None:
    parameters = {"precision": precision, "per_token": True, "calibration_bins": 2048, "calibration_samples": 50}

    with pytest.raises(ValueError, match="only a W8A16 component can declare per_token"):
        load_script("quantize").quantization_config(parameters)


def test_compile_main_rejects_an_invocation_not_named_after_the_build_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    load_script: Callable[[str], ModuleType],
) -> None:
    compile_module = load_script("compile")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compile.py",
            "--model",
            str(tmp_path / "model.onnx"),
            "--fidelity-dataset",
            str(tmp_path / "images"),
            "--output-dir",
            str(tmp_path / "out"),
            "--build-profile",
            "w8a16_w16a16",
            "--compile-invocation",
            "rf_detr",
        ],
    )

    with pytest.raises(SystemExit) as stopped:
        compile_module.main()

    assert stopped.value.code == 2
    assert "a build profile compiles in one invocation named after it" in capsys.readouterr().err


def test_the_decoder_calibrates_in_every_build_profile(load_script: Callable[[str], ModuleType]) -> None:
    # AFE runs the decoder's query sine embedding as an INT8 lookup table even at W16A16.
    compile_module = load_script("compile")

    for profile in _metadata()["build_profiles"]:
        decoder = compile_module.component_parameters(MODEL_DIR, profile["id"], "decoder")
        assert "calibration_samples" in decoder, profile["id"]


def test_only_calibrated_components_select_calibration_images(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    for index in range(8):
        Image.new("RGB", (2, 2), color=(index, index, index)).save(tmp_path / f"{index}.jpg")
    calibrated = {
        "backbone": {"precision": "w8a16", "per_token": True},
        "decoder": {"precision": "w16a16", "calibration_bins": 2048, "calibration_samples": 3},
    }
    uncalibrated = {"backbone": {"precision": "w8a16"}, "decoder": {"precision": "w16a16"}}
    selection = {"seed": 42, "offset": 3, "samples": 3}

    assert calibration.calibration_names(uncalibrated, None, tmp_path, selection) == ()
    names = calibration.calibration_names(calibrated, tmp_path, tmp_path, selection)
    assert names == calibration.select_images(tmp_path, 42, 0, 3)
    assert calibration.fidelity_names(tmp_path, selection) == calibration.select_images(tmp_path, 42, 3, 3)
    with pytest.raises(ValueError, match="require --dataset"):
        calibration.calibration_names(calibrated, None, tmp_path, selection)
    with pytest.raises(ValueError, match="same verified dataset"):
        calibration.calibration_names(calibrated, tmp_path / "other", tmp_path, selection)
    mismatched = {**calibrated, "backbone": {"precision": "w8a8", "calibration_bins": 1024, "calibration_samples": 4}}
    with pytest.raises(ValueError, match="must use the same images"):
        calibration.calibration_names(mismatched, tmp_path, tmp_path, selection)
    with pytest.raises(ValueError, match="begin after the calibration images"):
        calibration.calibration_names(calibrated, tmp_path, tmp_path, {**selection, "offset": 2})


@pytest.mark.parametrize(("precision", "fp32_intermediates"), [("w8a8", False), ("w8a16", True), ("w16a16", True)])
def test_bf16_activation_layer_norms_keep_fp32_intermediates(
    precision: str, fp32_intermediates: bool, tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    compile_module = load_script("compile")
    calls = []

    def compile_component(output_path: str, log_level: int | None, **options: object) -> None:
        calls.append(options)

    quantized = SimpleNamespace(compile=compile_component)

    # The fake writes no MPK, so the component also fails instead of passing an empty build directory on.
    with pytest.raises(RuntimeError, match="expected one MPK"):
        compile_module.compile_component(quantized, tmp_path / "backbone", "backbone", precision)

    assert calls == [{"layer_norm_use_fp32_intermediates": fp32_intermediates}]


@pytest.mark.parametrize("decoder_calibrates", [True, False])
def test_backbone_outputs_survive_the_file_between_processes(
    decoder_calibrates: bool, tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    helpers = load_script("utils.compile_helpers")
    arrays = [np.full((1, 2), index, dtype=np.float32) for index in range(5)]
    outputs = helpers.BackboneOutputs(*arrays[:3])
    if decoder_calibrates:
        outputs.calibration_features, outputs.calibration_proposals = arrays[3:]

    outputs.save(tmp_path / "backbone_outputs.npz")
    loaded = helpers.BackboneOutputs.load(tmp_path / "backbone_outputs.npz")

    for name, value in vars(outputs).items():
        if value is None:
            assert getattr(loaded, name) is None, name
        else:
            np.testing.assert_array_equal(getattr(loaded, name), value)


def test_backbone_features_convert_to_the_onnx_boundary_layout(load_script: Callable[[str], ModuleType]) -> None:
    helpers = load_script("utils.compile_helpers")
    batch, channels, height, width = helpers.BOUNDARY_SHAPES[helpers.FEATURES]
    nchw = np.arange(batch * channels * height * width, dtype=np.float32).reshape(batch, channels, height, width)

    np.testing.assert_array_equal(helpers.features_to_nchw(nchw.transpose(0, 2, 3, 1)), nchw)
    assert helpers.features_to_nchw(nchw) is nchw
    with pytest.raises(RuntimeError, match="unexpected backbone feature shape"):
        helpers.features_to_nchw(nchw[:, :1])


def test_mask_logits_convert_to_the_onnx_output_layout(load_script: Callable[[str], ModuleType]) -> None:
    helpers = load_script("utils.compile_helpers")
    batch, queries, height, width = helpers.OUTPUT_SHAPES["masks"]
    nchw = np.arange(batch * queries * height * width, dtype=np.float32).reshape(batch, queries, height, width)

    np.testing.assert_array_equal(helpers.masks_to_nchw(nchw.transpose(0, 2, 3, 1)), nchw)
    assert helpers.masks_to_nchw(nchw) is nchw
    with pytest.raises(RuntimeError, match="unexpected mask logit shape"):
        helpers.masks_to_nchw(nchw[:, :1])


def test_model_declares_onnx_and_whole_model_benchmarks() -> None:
    model = load_metadata(MODEL_DIR)

    for profile in model["build_profiles"]:
        assert profile["compile_invocations"] == [{"id": profile["id"], "components": ["backbone", "decoder"]}]
    assert model["components"][0]["source"]["type"] == "conversion"
    assert model["calibrations"][0]["dataset"]["id"] == "coco-2017"
    assert model["numerical_fidelity"]["outputs"] == ["dets", "labels", "masks"]
    assert list(model["accuracy"]["datasets"]) == ["coco-2017-val"]
    assert model["performance"] == {}


def _gelu_mlp() -> onnx.ModelProto:
    rng = np.random.RandomState(0)
    prefix = "/model/model/backbone/backbone/encoder/layer.0/mlp"
    constant = onnx.numpy_helper.from_array
    return _model(
        [
            onnx.helper.make_node("MatMul", ["x", "w1"], ["fc1"], name=f"{prefix}/fc1/MatMul"),
            onnx.helper.make_node("Add", ["b1", "fc1"], ["hidden"], name=f"{prefix}/fc1/Add"),
            onnx.helper.make_node("Div", ["hidden", "root_two"], ["scaled"], name=f"{prefix}/activation/Div"),
            onnx.helper.make_node("Erf", ["scaled"], ["erf"], name=f"{prefix}/activation/Erf"),
            onnx.helper.make_node("Add", ["erf", "one"], ["shift"], name=f"{prefix}/activation/Add"),
            onnx.helper.make_node("Mul", ["hidden", "shift"], ["gate"], name=f"{prefix}/activation/Mul"),
            onnx.helper.make_node("Mul", ["gate", "half"], ["gelu"], name=f"{prefix}/activation/Mul_1"),
            onnx.helper.make_node("MatMul", ["gelu", "w2"], ["y"], name=f"{prefix}/fc2/MatMul"),
        ],
        [_value("x", [1, 4, 8])],
        [_value("y", [1, 4, 8])],
        [
            constant(rng.standard_normal((8, 16)).astype(np.float32), "w1"),
            constant(rng.standard_normal(16).astype(np.float32), "b1"),
            constant(rng.standard_normal((16, 8)).astype(np.float32), "w2"),
            constant(np.array(np.sqrt(2), dtype=np.float32), "root_two"),
            constant(np.array(1, dtype=np.float32), "one"),
            constant(np.array(0.5, dtype=np.float32), "half"),
        ],
    )


def test_surgery_folds_gelu_constants_into_the_mlp_weights(load_script: Callable[[str], ModuleType]) -> None:
    from onnx.reference import ReferenceEvaluator

    surgery = load_script("surgery")
    model = _gelu_mlp()
    x = np.random.RandomState(1).standard_normal((1, 4, 8)).astype(np.float32)
    expected = ReferenceEvaluator(model).run(None, {"x": x})[0]

    result = surgery.fold_gelu_constants(model, 1)

    assert [node.op_type for node in result.graph.node] == ["MatMul", "Add", "Erf", "Add", "Mul", "MatMul"]
    np.testing.assert_allclose(ReferenceEvaluator(result).run(None, {"x": x})[0], expected, rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="expected 2"):
        surgery.fold_gelu_constants(_gelu_mlp(), 2)


def _query_sine_embedding(width: int = 8) -> onnx.ModelProto:
    prefix = "/model/model/decoder"
    constant = onnx.numpy_helper.from_array
    temperatures = 10000 ** (2 * (np.arange(width) // 2) / width)
    nodes = [
        onnx.helper.make_node("Split", ["coords", "ones"], [f"c{k}" for k in range(4)], name=f"{prefix}/Split", axis=-1)
    ]
    blocks = []
    # The exporter embeds (y, x, w, h); the merge must keep that column order.
    for block, k in enumerate((1, 0, 2, 3)):
        names = {
            part: f"{part}{block}"
            for part in ("scaled", "angles", "even", "odd", "sin", "cos", "us", "uc", "pair", "flat")
        }
        nodes += [
            onnx.helper.make_node("Mul", [f"c{k}", "scale"], [names["scaled"]], name=f"{prefix}/Mul_{block}"),
            onnx.helper.make_node(
                "Div", [names["scaled"], "temperatures"], [names["angles"]], name=f"{prefix}/Div_{block}"
            ),
            onnx.helper.make_node(
                "Slice",
                [names["angles"], "zero", "end", "last", "two"],
                [names["even"]],
                name=f"{prefix}/Slice_{block}a",
            ),
            onnx.helper.make_node(
                "Slice", [names["angles"], "one", "end", "last", "two"], [names["odd"]], name=f"{prefix}/Slice_{block}b"
            ),
            onnx.helper.make_node("Sin", [names["even"]], [names["sin"]], name=f"{prefix}/Sin_{block}"),
            onnx.helper.make_node("Cos", [names["odd"]], [names["cos"]], name=f"{prefix}/Cos_{block}"),
            onnx.helper.make_node(
                "Unsqueeze", [names["sin"], "axis"], [names["us"]], name=f"{prefix}/Unsqueeze_{block}a"
            ),
            onnx.helper.make_node(
                "Unsqueeze", [names["cos"], "axis"], [names["uc"]], name=f"{prefix}/Unsqueeze_{block}b"
            ),
            onnx.helper.make_node(
                "Concat", [names["us"], names["uc"]], [names["pair"]], name=f"{prefix}/Concat_{block}", axis=-1
            ),
            onnx.helper.make_node(
                "Reshape", [names["pair"], "flat_shape"], [names["flat"]], name=f"{prefix}/Reshape_{block}"
            ),
        ]
        blocks.append(names["flat"])
    nodes.append(onnx.helper.make_node("Concat", blocks, ["embedding"], name=f"{prefix}/Concat_9", axis=-1))
    return _model(
        nodes,
        [_value("coords", [1, 3, 4])],
        [_value("embedding", [1, 3, 4 * width])],
        [
            constant(np.ones(4, dtype=np.int64), "ones"),
            constant(np.array(2 * np.pi, dtype=np.float32), "scale"),
            constant(temperatures.astype(np.float32), "temperatures"),
            constant(np.array([0], dtype=np.int64), "zero"),
            constant(np.array([1], dtype=np.int64), "one"),
            constant(np.array([np.iinfo(np.int64).max], dtype=np.int64), "end"),
            constant(np.array([-1], dtype=np.int64), "last"),
            constant(np.array([2], dtype=np.int64), "two"),
            constant(np.array([-1], dtype=np.int64), "axis"),
            constant(np.array([1, 3, width], dtype=np.int64), "flat_shape"),
        ],
    )


def test_surgery_merges_the_query_sine_embedding_into_one_sin(load_script: Callable[[str], ModuleType]) -> None:
    from onnx.reference import ReferenceEvaluator

    surgery = load_script("surgery")
    model = _query_sine_embedding()
    coords = np.random.RandomState(2).uniform(0, 1, (1, 3, 4)).astype(np.float32)
    expected = ReferenceEvaluator(model).run(None, {"coords": coords})[0]

    result = surgery.merge_query_sine_embedding(model)

    assert [node.op_type for node in result.graph.node] == ["MatMul", "Add", "Sin"]
    np.testing.assert_allclose(ReferenceEvaluator(result).run(None, {"coords": coords})[0], expected, atol=1e-5)


def test_mixed_precision_marks_bf16_operations_and_their_first_readers(
    load_script: Callable[[str], ModuleType],
) -> None:
    quantize = load_script("quantize")
    constant = onnx.numpy_helper.from_array
    model = _model(
        [
            onnx.helper.make_node("LayerNormalization", ["x", "gamma", "beta"], ["normed"], name="norm", axis=-1),
            onnx.helper.make_node("Reshape", ["normed", "shape"], ["tokens"], name="tokens"),
            onnx.helper.make_node("MatMul", ["tokens", "w"], ["projected"], name="projection"),
            onnx.helper.make_node("Add", ["b", "projected"], ["y"], name="bias"),
            onnx.helper.make_node("Relu", ["normed"], ["z"], name="relu"),
        ],
        [_value("x", [1, 4, 8])],
        [_value("y", [4, 8]), _value("z", [1, 4, 8])],
        [
            constant(np.ones(8, dtype=np.float32), "gamma"),
            constant(np.zeros(8, dtype=np.float32), "beta"),
            constant(np.array([4, 8], dtype=np.int64), "shape"),
            constant(np.eye(8, dtype=np.float32), "w"),
            constant(np.zeros(8, dtype=np.float32), "b"),
        ],
    )

    helpers = load_script("utils.compile_helpers")
    marks = helpers.precision_marks(model, {"norm", "relu"}, quantize.LAYOUT_OPS)
    helpers.insert_precision_hints(model, marks)

    onnx.checker.check_model(model)
    assert marks == {"norm": "bfloat16", "relu": "bfloat16", "projection": "int8"}
    assert [
        (node.name, *(onnx.helper.get_attribute_value(a).decode() for a in node.attribute if a.name == "precision"))
        for node in model.graph.node
    ] == [
        ("norm",),
        ("norm/AnnotatePrecision", "bfloat16"),
        ("tokens",),
        ("projection",),
        ("projection/AnnotatePrecision", "int8"),
        ("bias",),
        ("relu",),
        ("relu/AnnotatePrecision", "bfloat16"),
    ]
    # Readers and graph outputs keep their value names; the marks sit in between.
    assert model.graph.node[2].input[0] == "normed" and model.graph.node[7].output[0] == "z"
    assert [output.name for output in model.graph.output] == ["y", "z"]


def test_only_the_outputs_region_promotes_the_operations_producing_backbone_outputs(
    load_script: Callable[[str], ModuleType],
) -> None:
    quantize = load_script("quantize")

    def node(name: str, op_type: str) -> SimpleNamespace:
        return SimpleNamespace(name=name, op_type=op_type)

    found = {
        "residual": [node("norm", "LayerNormalization")],
        "head": [node("exp", "Exp"), node("box", "Add"), node("boxes", "Concat")],
        "outputs": [node("box", "Add"), node("boxes", "Concat")],
    }

    assert quantize._promoted(found, ["residual", "head"]) == {"norm", "exp"}
    assert quantize._promoted(found, ["residual", "head", "outputs"]) == {"norm", "exp", "box", "boxes"}


def test_decoder_regions_leave_the_mask_branch_int8(load_script: Callable[[str], ModuleType]) -> None:
    quantize = load_script("quantize")
    softmaxes = [f"softmax_{index}" for index in range(quantize.DECODER_SOFTMAXES)]
    values = ["features", *softmaxes]
    nodes = [
        onnx.helper.make_node("Softmax", [source], [name], name=name, axis=-1)
        for source, name in zip(values, softmaxes, strict=False)
    ]
    nodes += [
        onnx.helper.make_node("Relu", [values[-1]], ["dets"], name="box"),
        onnx.helper.make_node("Neg", [values[-1]], ["labels"], name="class"),
        onnx.helper.make_node("Relu", ["features"], ["mask_features"], name="mask_head"),
        onnx.helper.make_node("Mul", ["mask_features", values[-1]], ["masks"], name="mask_product"),
    ]
    model = _model(nodes, [_value("features", [1, 4])], [_value(name, [1, 4]) for name in ("dets", "labels", "masks")])

    found = quantize._decoder_region_operations(model)

    assert {node.name for node in found["transformer"]} == {*softmaxes, "box", "class"}
    assert {node.name for node in found["outputs"]} == {"box", "class", "mask_product"}
    assert quantize._promoted(found, ["transformer", "outputs"]) == {*softmaxes, "box", "class", "mask_product"}
    with pytest.raises(ValueError, match=f"expected {quantize.DECODER_SOFTMAXES} decoder softmaxes, found"):
        quantize._decoder_region_operations(_model(nodes[1:], model.graph.input, model.graph.output))


def test_bf16_regions_require_the_mixed_token(load_script: Callable[[str], ModuleType]) -> None:
    quantize = load_script("quantize")
    w16a16 = {"precision": "w16a16"}

    def regions(profile_id: str, backbone: dict, decoder: dict = w16a16) -> dict[str, list[str]]:
        return quantize.component_bf16_regions(profile_id, {"backbone": backbone, "decoder": decoder})

    w8a8 = {"precision": "w8a8", "bf16_regions": ["residual", "head"]}
    assert regions("w8a8_mixed_w16a16", w8a8) == {"backbone": ["residual", "head"], "decoder": []}
    assert regions("w8a8_w16a16", {"precision": "w8a8"}) == {"backbone": [], "decoder": []}
    mixed_decoder = {"precision": "w8a8", "bf16_regions": ["transformer", "outputs"]}
    assert regions("w8a16_w8a8_mixed", {"precision": "w8a16"}, mixed_decoder) == {
        "backbone": [],
        "decoder": ["transformer", "outputs"],
    }
    with pytest.raises(ValueError, match="must have the mixed token"):
        regions("w8a8_w16a16", w8a8)
    with pytest.raises(ValueError, match="must have the mixed token"):
        regions("w8a8_mixed_w16a16", {"precision": "w8a8"})
    with pytest.raises(ValueError, match=r"unknown backbone BF16 regions \['embed'\]"):
        regions("w8a8_mixed_w16a16", {"precision": "w8a8", "bf16_regions": ["embed"]})
    with pytest.raises(ValueError, match=r"unknown decoder BF16 regions \['residual'\]"):
        regions("w8a16_w8a8_mixed", {"precision": "w8a16"}, {"precision": "w8a8", "bf16_regions": ["residual"]})
    with pytest.raises(ValueError, match="distinct regions of a W8A8 backbone"):
        regions("w8a16_mixed_w16a16", {"precision": "w8a16", "bf16_regions": ["residual"]})
    with pytest.raises(ValueError, match="distinct regions of a W8A8 backbone"):
        regions("w8a8_mixed_w16a16", {"precision": "w8a8", "bf16_regions": ["residual", "residual"]})
    with pytest.raises(ValueError, match="distinct regions of a W8A8 decoder"):
        regions("w8a8_w16a16_mixed", {"precision": "w8a8"}, {**w16a16, "bf16_regions": ["transformer"]})


def test_the_bf16_guard_requires_the_operations_afe_quantized_in_bf16(
    load_script: Callable[[str], ModuleType],
) -> None:
    quantize = load_script("quantize")
    from afe.core.configs import QuantizationPrecision

    bf16 = QuantizationPrecision.BFLOAT_16
    softmax, add = type("SoftmaxOp", (), {}), type("AddActivationOp", (), {})

    def node(operation: type, precision: object) -> SimpleNamespace:
        config = SimpleNamespace(quantization_precision=SimpleNamespace(value=precision))
        return SimpleNamespace(ir=SimpleNamespace(operation=operation(), quant_config=config))

    def quantized(*nodes: SimpleNamespace) -> SimpleNamespace:
        return SimpleNamespace(_net=SimpleNamespace(iter_nodes_recursive=lambda: iter(nodes)))

    blocks = quantize.GLOBAL_ATTENTION_BLOCKS
    global_softmaxes = [node(softmax, bf16) for _ in range(blocks)]

    def require(nodes: list[SimpleNamespace], component_id: str, regions: list[str]) -> None:
        quantize.require_mixed_precision(quantized(*nodes), component_id, regions)

    require([*global_softmaxes, node(softmax, "int8")], "backbone", ["attention_global"])
    require([node(add, bf16), node(softmax, "int8")], "backbone", ["residual"])
    decoder_softmaxes = [node(softmax, bf16) for _ in range(quantize.DECODER_SOFTMAXES)]
    require(decoder_softmaxes, "decoder", ["transformer", "outputs"])
    with pytest.raises(RuntimeError, match=f"including {blocks} softmaxes"):
        require(global_softmaxes[:-1], "backbone", ["attention_global"])
    with pytest.raises(RuntimeError, match="including 0 softmaxes"):
        require([node(add, "int8")], "backbone", ["residual"])
    with pytest.raises(RuntimeError, match="including 0 softmaxes"):
        require([node(add, bf16), node(softmax, bf16)], "backbone", ["residual"])
    with pytest.raises(RuntimeError, match=f"including {quantize.DECODER_SOFTMAXES} softmaxes"):
        require(decoder_softmaxes[:-1], "decoder", ["transformer"])


def test_an_afe_system_exit_fails_the_step(
    monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    helpers = load_script("utils.compile_helpers")
    monkeypatch.setattr(helpers.logging, "basicConfig", lambda **_: None)

    def quantize() -> None:
        raise SystemExit()

    with pytest.raises(RuntimeError, match="quantize stopped in AFE"):
        helpers.run_worker(quantize, {})


def _afe_stand_in(name: str) -> MagicMock:
    """The conftest stand-in for an AFE module, or a skip where the Model Compiler is installed."""
    module = sys.modules.get(name)
    if not isinstance(module, MagicMock):
        pytest.skip(f"{name} is installed; these checks read its conftest stand-in")
    return module


def _relu_graph() -> onnx.ModelProto:
    return _model([onnx.helper.make_node("Relu", ["x"], ["y"], name="relu")], [_value("x", [1])], [_value("y", [1])])


def _declared_profiles() -> list[str]:
    return [profile["id"] for profile in _metadata()["build_profiles"]]


# model.yaml keeps the w8a8_mixed_w16a16 recipe, which marks the backbone, commented out; compile.py still supports it.
BACKBONE_MIXED_PARAMETERS = {
    "backbone": {
        "precision": "w8a8",
        "calibration_bins": 2048,
        "calibration_samples": 20,
        "bf16_regions": ["residual", "attention_global", "projector", "head", "outputs"],
    },
    "decoder": {"precision": "w16a16", "calibration_bins": 2048, "calibration_samples": 20},
}


def _use_backbone_mixed_recipe(monkeypatch: pytest.MonkeyPatch, *modules: ModuleType) -> None:
    """Make each module read the kept w8a8_mixed_w16a16 recipe as if model.yaml declared it."""
    for module in modules:
        monkeypatch.setattr(
            module, "component_parameters", lambda _, __, component_id: BACKBONE_MIXED_PARAMETERS[component_id]
        )


@pytest.mark.parametrize("component_id", ["backbone", "decoder"])
@pytest.mark.parametrize("profile_id", _declared_profiles())
def test_mixed_precision_leaves_the_converted_graph_unmarked_without_regions(
    profile_id: str, component_id: str, load_script: Callable[[str], ModuleType]
) -> None:
    quantize = load_script("quantize")
    model = _relu_graph()
    regions = quantize.component_parameters(MODEL_DIR, profile_id, component_id).get("bf16_regions")

    if regions:
        # A real component is needed to find the regions; a graph without them is rejected before any mark.
        expected = {"backbone": "backbone blocks", "decoder": "decoder softmaxes"}[component_id]
        with pytest.raises(ValueError, match=expected):
            quantize.apply_mixed_precision(model, profile_id, component_id)
        return

    assert quantize.apply_mixed_precision(model, profile_id, component_id) is model


# Named recipe_id, not profile_id, so the kept w8a8_mixed_w16a16 recipe runs instead of being skipped as undeclared.
@pytest.mark.parametrize(
    ("recipe_id", "component_id"), [("w8a16_w8a8_mixed", "decoder"), ("w8a8_mixed_w16a16", "backbone")]
)
def test_mixed_precision_marks_a_copy_and_reads_the_profile(
    recipe_id: str, component_id: str, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    quantize = load_script("quantize")
    if recipe_id == "w8a8_mixed_w16a16":
        _use_backbone_mixed_recipe(monkeypatch, quantize)
    model = _model(
        [
            onnx.helper.make_node("Relu", ["x"], ["hidden"], name="inside"),
            onnx.helper.make_node("Relu", ["hidden"], ["y"], name="reader"),
        ],
        [_value("x", [1])],
        [_value("y", [1])],
    )
    original = model.SerializeToString()
    regions = quantize.COMPONENT_BF16_REGIONS[component_id]
    monkeypatch.setattr(
        quantize, f"_{component_id}_region_operations", lambda graph: dict.fromkeys(regions, [graph.graph.node[0]])
    )

    marked = quantize.apply_mixed_precision(model, recipe_id, component_id)

    assert model.SerializeToString() == original
    assert [(node.name, node.op_type) for node in marked.graph.node] == [
        ("inside", "Relu"),
        ("inside/AnnotatePrecision", "AnnotatePrecision"),
        ("reader", "Relu"),
        ("reader/AnnotatePrecision", "AnnotatePrecision"),
    ]
    # The profile marks only the component that declares regions.
    other = {"backbone": "decoder", "decoder": "backbone"}[component_id]
    assert quantize.apply_mixed_precision(model, recipe_id, other) is model


def test_mixed_precision_rejects_an_undeclared_profile(load_script: Callable[[str], ModuleType]) -> None:
    with pytest.raises(ValidationError, match="unknown build profile: w8a16_mixed"):
        load_script("quantize").apply_mixed_precision(_relu_graph(), "w8a16_mixed", "decoder")


def _fake_mpk(
    directory: Path, name: str, interface: dict, host_processor: str | None = None, repeat_input: bool = False
) -> None:
    """Write an MPK whose manifest has the component interface the one-MLA audit accepts.

    host_processor adds a host plugin before the MLA one, and repeat_input lists the first input twice.
    """
    input_nodes = [{"name": tensor, "size": size} for tensor, size in interface["input_bytes"].items()]
    manifest = {
        "input_nodes": input_nodes + input_nodes[:1] if repeat_input else input_nodes,
        "plugins": [
            {
                "processor": "MLA",
                "sequence": 1,
                "config_params": {"kernel": "pass_through"},
                "output_nodes": [{"size": size} for size in interface["output_bytes"]],
            }
        ],
    }
    if host_processor:
        manifest["plugins"].insert(0, {"processor": host_processor, "sequence": 0, "config_params": {}})
    with tarfile.open(directory / f"{name}_mpk.tar.gz", "w:gz") as archive:
        for member, content in ((f"{name}.elf", b"elf"), (f"{name}_mpk.json", json.dumps(manifest).encode())):
            info = tarfile.TarInfo(member)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))


def _images(directory: Path, count: int) -> Path:
    """A dataset directory of solid images whose level is their index."""
    directory.mkdir()
    for index in range(count):
        Image.new("RGB", (2, 2), color=(index, index, index)).save(directory / f"{index:02d}.jpg")
    return directory


# Named recipe_id, not profile_id, so the kept w8a8_mixed_w16a16 recipe runs instead of being skipped as undeclared.
@pytest.mark.parametrize("recipe_id", [*_declared_profiles(), "w8a8_mixed_w16a16"])
def test_the_decoder_calibrates_and_measures_fidelity_on_the_quantized_backbone_outputs(
    recipe_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    # Calibration batches and execute inputs then reach the stand-in compiler as plain dicts keyed by input name.
    monkeypatch.setattr(_afe_stand_in("afe.apis.defines"), "InputName", str)
    monkeypatch.setattr(_afe_stand_in("afe.core.utils"), "convert_data_generator_to_iterable", lambda data: data)
    monkeypatch.setattr(_afe_stand_in("sima_utils.data.data_generator"), "DataGenerator", dict)
    compile_module = load_script("compile")
    if recipe_id == "w8a8_mixed_w16a16":
        _use_backbone_mixed_recipe(monkeypatch, compile_module)
    calibration = load_script("calibration")
    surgery = load_script("surgery")
    dataset = _images(tmp_path / "coco", 55)
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    parameters = {
        component_id: compile_module.component_parameters(MODEL_DIR, recipe_id, component_id)
        for component_id in compile_module.COMPONENT_IDS
    }
    selection = _metadata()["numerical_fidelity"]["selection"]
    calibration_names = calibration.calibration_names(parameters, dataset, dataset, selection)
    evaluation_names = calibration.fidelity_names(dataset, selection)
    batch, channels, height, width = surgery.BOUNDARY_SHAPES[surgery.FEATURES]

    # Each output depends on the image, so a wrong image or a wrong pairing changes what the decoder receives.
    def backbone(inputs: dict) -> list[np.ndarray]:
        level = float(inputs[surgery.INPUT][0, 0, 0, 0])
        count = surgery.PROPOSAL_COUNT
        scores = np.cos(np.arange(count, dtype=np.float32) * (1 + level))[None]
        boxes = level + np.arange(count * 4, dtype=np.float32).reshape(1, count, 4)
        return [np.full((batch, height, width, channels), level, dtype=np.float32), scores, boxes]

    def decoder(inputs: dict) -> list[np.ndarray]:
        level = inputs[surgery.FEATURES][0, 0, 0, 0]
        labels = np.full(surgery.OUTPUT_SHAPES["labels"], level, dtype=np.float32)
        # The mask logits come back NHWC, as AFE may return them.
        _, queries, mask_height, mask_width = surgery.OUTPUT_SHAPES["masks"]
        masks = np.full((1, mask_height, mask_width, queries), level, dtype=np.float32)
        return [inputs[surgery.PROPOSALS], labels, masks]

    def handoff(image: np.ndarray) -> tuple[float, np.ndarray]:
        """The feature level and top proposals the decoder must receive for one NCHW image."""
        _, scores, boxes = backbone({surgery.INPUT: calibration.to_afe_layout(image[None])})
        return float(image[0, 0, 0]), calibration.select_top_proposals(scores, boxes)[0]

    quantized_calls, imported, checked, compiled = [], [], [], []

    def quantize(**options: object) -> SimpleNamespace:
        quantized_calls.append(options)
        execute = backbone if str(options["model_name"]).endswith("backbone") else decoder
        return SimpleNamespace(execute=lambda inputs, use_jax: execute(inputs))

    monkeypatch.setattr(compile_module, "onnx_source", lambda graph, **options: imported.append(options) or graph)
    monkeypatch.setattr(compile_module, "load_model", lambda importer, target: SimpleNamespace(quantize=quantize))
    monkeypatch.setattr(
        compile_module,
        "require_mixed_precision",
        lambda quantized, component_id, regions: checked.append((component_id, regions)),
    )
    # Compiling and auditing an MPK have their own tests; the steps pass each other only arrays in build_dir.
    monkeypatch.setattr(
        compile_module,
        "compile_component",
        lambda quantized, directory, component_id, precision: compiled.append((component_id, precision)),
    )
    evaluation = [handoff(image) for image in calibration.load_images(dataset, evaluation_names)]
    np.savez(
        build_dir / load_script("utils.compile_helpers").REFERENCE_OUTPUTS,
        dets=np.stack([proposals for _, proposals in evaluation]),
        labels=np.stack([np.full(surgery.OUTPUT_SHAPES["labels"][1:], level) for level, _ in evaluation]),
        masks=np.stack([np.full(surgery.OUTPUT_SHAPES["masks"][1:], level) for level, _ in evaluation]),
    )

    compile_module.compile_backbone(
        graph=tmp_path / "backbone.onnx",
        build_dir=build_dir,
        profile_id=recipe_id,
        parameters=parameters,
        calibration_dataset=dataset,
        calibration_names=calibration_names,
        fidelity_dataset=dataset,
        evaluation_names=evaluation_names,
    )
    compile_module.compile_decoder(tmp_path / "decoder.onnx", build_dir, recipe_id, parameters["decoder"], "candidate")

    regions = {component_id: declared.get("bf16_regions") for component_id, declared in parameters.items()}
    assert checked == [(component_id, regions[component_id]) for component_id in parameters if regions[component_id]]
    assert compiled == [(component_id, parameters[component_id]["precision"]) for component_id in parameters]
    assert [options["model_name"] for options in quantized_calls] == [
        f"{MODEL_DIR.name}_{recipe_id}_{component_id}" for component_id in parameters
    ]
    backbone_input, decoder_input = imported
    assert backbone_input["shape_dict"] == {surgery.INPUT: tuple(surgery.INPUT_SHAPE)}
    assert decoder_input["shape_dict"] == {
        name: tuple(surgery.BOUNDARY_SHAPES[name]) for name in (surgery.FEATURES, surgery.PROPOSALS)
    }
    for options in imported:
        assert options["layout"] == "NCHW"
        assert options["flexible_batch_size"] is True

    backbone_options, decoder_options = quantized_calls
    images = calibration.load_images(dataset, calibration_names)
    if "calibration_samples" in parameters["backbone"]:
        np.testing.assert_array_equal(
            backbone_options["calibration_data"][surgery.INPUT], calibration.to_afe_layout(images)
        )
    else:
        assert backbone_options["calibration_data"] is None
    # The decoder calibrates on the quantized backbone's NHWC features and the top proposals the host selects.
    expected = [handoff(image) for image in images]
    decoder_data = decoder_options["calibration_data"]
    np.testing.assert_array_equal(
        decoder_data[surgery.FEATURES],
        np.stack([np.full((height, width, channels), level, dtype=np.float32) for level, _ in expected]),
    )
    np.testing.assert_array_equal(decoder_data[surgery.PROPOSALS], np.stack([proposals for _, proposals in expected]))
    # Fidelity pairs each evaluation image's decoder outputs with its reference, so they agree exactly.
    fidelity = json.loads((build_dir / "fidelity.json").read_text(encoding="utf-8"))
    assert fidelity["samples"] == len(evaluation_names)
    assert [metric["max_absolute_error"] for metric in fidelity["metrics"]] == [0.0] * len(surgery.OUTPUTS)


# Named recipe_id, not profile_id, so the kept w8a8_mixed_w16a16 recipe runs instead of being skipped as undeclared.
@pytest.mark.parametrize("recipe_id", [*_declared_profiles(), "w8a8_mixed_w16a16"])
def test_compile_records_the_graph_and_precision_of_each_component(
    recipe_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    compile_module = load_script("compile")
    if recipe_id == "w8a8_mixed_w16a16":
        _use_backbone_mixed_recipe(monkeypatch, compile_module)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    dataset = _images(tmp_path / "coco", 55)
    sources = {"backbone": tmp_path / "backbone.onnx", "decoder": tmp_path / "decoder.onnx"}
    for component_id, source in sources.items():
        source.write_bytes(f"converted {component_id}".encode())
    compiled, candidates = {}, []

    # Each step leaves the files the next one reads; the steps have their own tests.
    def run_in_subprocess(target: Callable[..., None], **arguments: object) -> None:
        build_dir = arguments["build_dir"]
        if target is compile_module.prepare_graphs:
            for component_id, graph in arguments["marked_graphs"].items():
                graph.parent.mkdir(exist_ok=True)
                graph.write_bytes(f"marked {component_id}".encode())
            return
        component_id = "backbone" if target is compile_module.compile_backbone else "decoder"
        compiled[component_id] = arguments["graph"].read_bytes()
        directory = build_dir / f"{MODEL_DIR.name}_{recipe_id}_{component_id}"
        directory.mkdir()
        (directory / f"{directory.name}_mpk.tar.gz").write_bytes(b"mpk")
        if component_id == "decoder":
            candidates.append(arguments["candidate"])
            (build_dir / "fidelity.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(compile_module, "run_in_subprocess", run_in_subprocess)
    parameters = {
        component_id: compile_module.component_parameters(MODEL_DIR, recipe_id, component_id)
        for component_id in compile_module.COMPONENT_IDS
    }
    output_dir = tmp_path / "out"

    compile_module.compile_model(sources["backbone"], sources["decoder"], recipe_id, dataset, dataset, output_dir)

    # The converted graphs stay as published; a mixed profile compiles a marked copy of each component it marks.
    assert compiled == {
        component_id: f"{'marked' if declared.get('bf16_regions') else 'converted'} {component_id}".encode()
        for component_id, declared in parameters.items()
    }
    assert {component_id: source.read_bytes() for component_id, source in sources.items()} == {
        component_id: f"converted {component_id}".encode() for component_id in sources
    }
    manifest = json.loads((output_dir / "compile-outputs.json").read_text(encoding="utf-8"))
    assert manifest["derived_graphs"] == [
        {"component_id": component_id, "sha256": hashlib.sha256(graph).hexdigest()}
        for component_id, graph in compiled.items()
    ]
    # The fidelity candidate names each component's declared precision and BF16 regions, with the host step between.
    (candidate,) = candidates
    backbone_text, decoder_text = candidate.split("CPU TopK/Gather")
    for component_id, text in (("backbone", backbone_text), ("decoder", decoder_text)):
        declared = parameters[component_id]
        assert component_id in text
        assert declared["precision"].upper() in text
        assert ("per-token" in text) is bool(declared.get("per_token"))
        assert ("BF16" in text) is bool(declared.get("bf16_regions"))
        assert all(region in text for region in declared.get("bf16_regions", []))


def test_the_mpk_audit_rejects_a_host_stage_a_repeated_input_or_another_interface(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    helpers = load_script("utils.compile_helpers")
    interfaces = helpers.COMPONENT_INTERFACES
    archive = tmp_path / "decoder_mpk.tar.gz"
    _fake_mpk(tmp_path, "decoder", interfaces["decoder"])

    helpers.audit_mpk(archive, "decoder")
    with pytest.raises(RuntimeError, match="MPK input interface mismatch"):
        helpers.audit_mpk(archive, "backbone")
    for processor in ("A65", "CPU"):
        _fake_mpk(tmp_path, "decoder", interfaces["decoder"], processor)
        with pytest.raises(RuntimeError, match="host=1"):
            helpers.audit_mpk(archive, "decoder")
    _fake_mpk(tmp_path, "decoder", interfaces["decoder"], repeat_input=True)
    with pytest.raises(RuntimeError, match="repeats an input"):
        helpers.audit_mpk(archive, "decoder")


def test_the_compiled_build_holds_audited_components_and_its_declared_fidelity(
    compiled: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    compile_module = load_script("compile")
    helpers = load_script("utils.compile_helpers")
    metadata = _metadata()
    declared = metadata["numerical_fidelity"]

    manifest = json.loads((compiled / "compile-outputs.json").read_text(encoding="utf-8"))
    fidelity = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))

    assert manifest["model_id"] == metadata["id"]
    assert sorted(output["component_id"] for output in manifest["outputs"]) == sorted(compile_module.COMPONENT_IDS)
    # Each MPK is one MLA segment with no host stage, at the tensor sizes the other component and the host expect.
    for output in manifest["outputs"]:
        helpers.audit_mpk(compiled / output["mpk_path"], output["component_id"])
    assert (fidelity["model_id"], fidelity["build_profile_id"]) == (metadata["id"], build_profile)
    assert fidelity["selection"] == declared["selection"]
    assert fidelity["samples"] == declared["selection"]["samples"]
    assert [metric["name"] for metric in fidelity["metrics"]] == declared["outputs"]


def _mixed_parameters(load_script: Callable[[str], ModuleType]) -> dict[str, dict]:
    compile_module = load_script("compile")
    return {
        component_id: compile_module.component_parameters(MODEL_DIR, "w8a16_w8a8_mixed", component_id)
        for component_id in compile_module.COMPONENT_IDS
    }


@pytest.mark.parametrize(
    ("backbone", "decoder", "message"),
    [
        ({}, {"bf16_regions": ["embed"]}, r"unknown decoder BF16 regions \['embed'\]"),
        ({}, {"bf16_regions": ["transformer", "transformer"]}, "distinct regions of a W8A8 decoder"),
        ({"bf16_regions": ["residual"]}, {}, "distinct regions of a W8A8 backbone"),
    ],
)
def test_compile_rejects_a_region_declaration_before_reading_data(
    backbone: dict,
    decoder: dict,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
) -> None:
    compile_module = load_script("compile")
    declared = _mixed_parameters(load_script)
    declared["backbone"] = {**declared["backbone"], **backbone}
    declared["decoder"] = {**declared["decoder"], **decoder}
    monkeypatch.setattr(compile_module, "component_parameters", lambda _, __, component_id: declared[component_id])
    started = []
    monkeypatch.setattr(compile_module, "run_in_subprocess", lambda target, **_: started.append(target.__name__))
    decoder_source = tmp_path / "decoder.onnx"
    onnx.save(_relu_graph(), decoder_source)
    source_bytes = decoder_source.read_bytes()
    # A missing dataset would fail on its first read, so the error below comes before any data access.
    missing = tmp_path / "missing"

    with pytest.raises(ValueError, match=message):
        compile_module.compile_model(
            tmp_path / "backbone.onnx", decoder_source, "w8a16_w8a8_mixed", missing, missing, tmp_path / "out"
        )

    assert started == []
    assert decoder_source.read_bytes() == source_bytes
    assert not (tmp_path / "out").exists()


def test_compile_refuses_a_mixed_profile_whose_marked_graph_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    compile_module = load_script("compile")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    started = []
    # Graph preparation "succeeds" without writing the marked copy; the decoder must not compile unmarked.
    monkeypatch.setattr(compile_module, "run_in_subprocess", lambda target, **_: started.append(target.__name__))
    dataset = tmp_path / "coco"
    dataset.mkdir()
    for index in range(55):
        Image.new("RGB", (2, 2), color=(index, index, index)).save(dataset / f"{index:02d}.jpg")

    with pytest.raises(RuntimeError, match="wrote no marked decoder"):
        compile_module.compile_model(
            tmp_path / "backbone.onnx",
            tmp_path / "decoder.onnx",
            "w8a16_w8a8_mixed",
            dataset,
            dataset,
            tmp_path / "out",
        )

    assert started == ["prepare_graphs"]


def test_graph_preparation_fails_when_a_mixed_profile_marks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    compile_module = load_script("compile")
    monkeypatch.setattr(compile_module, "save_reference", lambda *_: None)
    monkeypatch.setattr(compile_module, "load_images", lambda *_: np.zeros((1, 3, 384, 384), dtype=np.float32))
    monkeypatch.setattr(compile_module, "apply_mixed_precision", lambda model, profile_id, component_id: model)
    decoder_source = tmp_path / "decoder.onnx"
    onnx.save(_relu_graph(), decoder_source)
    marked = tmp_path / "graphs" / "decoder.onnx"

    with pytest.raises(RuntimeError, match="marked none"):
        compile_module.prepare_graphs(
            tmp_path / "backbone.onnx",
            decoder_source,
            {"decoder": marked},
            "w8a16_w8a8_mixed",
            tmp_path,
            ("0.jpg",),
            tmp_path,
        )

    assert not marked.exists()
