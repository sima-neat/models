from __future__ import annotations

import io
import json
import math
import random
import sys
import tarfile
import types
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, call

import numpy as np
import onnx
import pytest
from model_utils.compile import audit_float32_single_mla_mpk
from onnx import helper, numpy_helper
from PIL import Image


def _png(width: int, height: int) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (width, height), (200, 60, 40)).save(stream, format="PNG")
    return stream.getvalue()


def _write_archive(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


def _calibration_archive(path: Path) -> Path:
    """Five cal2017 images. The first has three objects, of which a crowd region is the largest, and the last none."""
    images = [{"id": index, "file_name": f"{index:012d}.jpg"} for index in range(5)]
    annotations = [
        {"image_id": 0, "area": 10.0, "bbox": [1, 1, 2, 5], "iscrowd": 0},
        {"image_id": 0, "area": 50.0, "bbox": [3, 4, 10, 5], "iscrowd": 0},
        {"image_id": 0, "area": 90.0, "bbox": [0, 0, 9, 10], "iscrowd": 1},
        *({"image_id": index, "area": 5.0, "bbox": [0, 0, 1, 5], "iscrowd": 0} for index in range(1, 4)),
    ]
    files = {f"coco/cal2017/{image['file_name']}": _png(40, 30) for image in images}
    files["coco/annotations/instances_cal2017.json"] = json.dumps(
        {"images": images, "annotations": annotations}
    ).encode()
    return _write_archive(path, files)


def _mpk(path: Path, component_id: str, precision: str, kernel: str | None = None) -> Path:
    """An archive with the plugin layout, interface sizes and last kernel of a CI build of the component."""
    if component_id == "image_encoder":
        inputs, outputs = {"batched_images": 3 * 1024 * 1024 * 4}, [256 * 64 * 64 * 4]
        last = {"w8a8": "dequantization_transform", "w16a16": "cast_transform"}[precision]
    else:
        inputs, outputs = {"image_embeddings": 256 * 64 * 64 * 4, "points": 6 * 8 * 4}, [3 * 4, 3 * 256 * 256 * 4]
        last = "pass_through"
    plugins = [
        {"sequence": 0, "processor": "EV74", "config_params": {"kernel": "cast_transform"}, "output_nodes": []},
        {"sequence": 1, "processor": "MLA", "config_params": {}, "output_nodes": []},
        {
            "sequence": 2,
            "processor": "EV74",
            "config_params": {"kernel": kernel or last},
            "output_nodes": [{"size": size} for size in outputs],
        },
    ]
    manifest = {"plugins": plugins, "input_nodes": [{"name": name, "size": size} for name, size in inputs.items()]}
    path.parent.mkdir(parents=True, exist_ok=True)
    return _write_archive(path, {"model_mpk.json": json.dumps(manifest).encode(), "model.elf": b"elf"})


def test_a_prompt_becomes_normalized_corners_and_one_hot_types(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    # A box on a 480x640 image: x scales by 1024/640 and y by 1024/480 before the half-pixel shift.
    points = calibration.prompt_inputs(
        [(64.0, 48.0), (320.0, 240.0)], ["box_top_left", "box_bottom_right"], (480, 640)
    )["points"]

    assert points.shape == (1, 6, 8)
    np.testing.assert_allclose(points[0, 0, :2], [(64 * 1.6 + 0.5) / 1024, (48 * 1024 / 480 + 0.5) / 1024])
    np.testing.assert_allclose(points[0, 2:, :2], -0.5 / 1024)
    # The one-hot types sit in columns 2 to 6: padding, negative, positive, box top-left, box bottom-right.
    assert points[0, :, 2].tolist() == [0, 0, 1, 1, 1, 1]
    assert (points[0, 0, 5], points[0, 1, 6]) == (1, 1)
    assert points[0, :, 2:7].sum() == 6 and not points[0, :, 7].any()
    with pytest.raises(ValueError, match="1 to 6 points"):
        calibration.prompt_inputs([(0.0, 0.0)] * 7, ["positive"] * 7, (10, 10))


def test_the_inference_class_builds_the_same_prompt_inputs(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    model = load_script("inference").EfficientsamVitT
    points, types, size = [(10.0, 20.0), (300.0, 200.0), (5.0, 6.0)], ["positive", "negative", "positive"], (720, 1280)

    expected = calibration.prompt_inputs(points, types, size)
    np.testing.assert_array_equal(model.prompt_array(points, types, size), expected["points"])
    assert (model.POINT_TYPES, model.MAX_POINTS, model.POINT_COLUMNS) == (
        calibration.POINT_TYPES,
        calibration.MAX_POINTS,
        calibration.POINT_COLUMNS,
    )
    graphs = load_script("surgery").COMPONENT_GRAPHS
    assert model.IMAGE_SIZE == calibration.SIZE
    assert graphs["image_encoder"]["inputs"]["batched_images"] == (1, 3, model.IMAGE_SIZE, model.IMAGE_SIZE)
    assert graphs["prompt_decoder"]["outputs"]["low_res_masks"] == (1, model.MASKS, model.MASK_SIZE, model.MASK_SIZE)
    with pytest.raises(ValueError, match="1 to 6 points"):
        model.prompt_array([(0.0, 0.0)] * 7, ["positive"] * 7, size)


def test_every_component_input_fills_whole_mla_words(load_script: Callable[[str], ModuleType]) -> None:
    # The MLA reads each input in whole 16-byte words, and the DevKit's Neat refuses an input that leaves one partly
    # filled. A multiple of 16 values fills them at INT8, and so at BF16 too.
    surgery = load_script("surgery")
    for component in surgery.COMPONENT_GRAPHS.values():
        for shape in component["inputs"].values():
            assert math.prod(shape) % 16 == 0, shape


def test_samples_use_each_images_largest_object_in_a_seeded_order(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    archive = _calibration_archive(tmp_path / "cal.tgz")

    boxes = calibration.largest_boxes(archive)
    assert boxes["cal2017/000000000000.jpg"] == [3, 4, 10, 5]  # the crowd region is not an object
    assert "cal2017/000000000004.jpg" not in boxes  # no annotated object, so no prompt
    expected = sorted(boxes)
    random.Random(42).shuffle(expected)
    assert [name for name, _ in calibration.select_samples(archive, 42, 1, 2)] == expected[1:3]
    with pytest.raises(ValueError, match="needs 5 annotated images"):
        calibration.select_samples(archive, 42, 2, 3)
    ((image, prompt),) = calibration.load_samples(archive, [("cal2017/000000000000.jpg", [3, 4, 10, 5])])
    assert (image.shape, image.dtype, float(image.max()) <= 1.0) == ((3, 1024, 1024), np.float32, True)
    assert prompt["points"][0, :2, 2:7].argmax(-1).tolist() == [3, 4]


def test_calibration_takes_the_images_before_the_fidelity_selection(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    archive = _calibration_archive(tmp_path / "cal.tgz")
    selection = {"seed": 42, "offset": 2, "samples": 2}
    parameters = {"image_encoder": {"calibration_samples": 2}, "prompt_decoder": {"calibration_samples": 2}}

    calibrated = calibration.calibration_names(parameters, archive, selection)
    measured = calibration.fidelity_names(archive, selection)
    expected = sorted(calibration.largest_boxes(archive))
    random.Random(42).shuffle(expected)
    assert [name for name, _ in calibrated + measured] == expected

    with pytest.raises(ValueError, match="pass --dataset"):
        calibration.calibration_names(parameters, None, selection)
    with pytest.raises(ValueError, match="begin after the calibration images"):
        calibration.calibration_names(parameters, archive, {**selection, "offset": 1})
    for decoder in ({"calibration_samples": 1}, {}):
        with pytest.raises(ValueError, match="same images"):
            calibration.calibration_names({**parameters, "prompt_decoder": decoder}, archive, selection)


def test_every_build_profile_calibrates_before_the_fidelity_images(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")
    metadata = recipe.load_metadata(recipe.MODEL_DIR)
    selection = metadata["numerical_fidelity"]["selection"]

    assert metadata["numerical_fidelity"]["outputs"] == [recipe.EMBEDDINGS, *recipe.OUTPUTS]
    for profile in metadata["build_profiles"]:
        parameters = [
            recipe.component_parameters(recipe.MODEL_DIR, profile["id"], component_id)
            for component_id in recipe.COMPONENT_IDS
        ]
        assert {item["precision"] for item in parameters} == {profile["id"]}
        assert {item["calibration_samples"] for item in parameters} <= set(range(1, selection["offset"] + 1))


def test_calibration_data_feeds_the_decoder_float32_embeddings_of_the_same_images(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    archive = _calibration_archive(tmp_path / "cal.tgz")
    # A stand-in encoder whose embedding is the image's 16x16 average, so each embedding belongs to its image.
    graph = helper.make_graph(
        [
            helper.make_node(
                "AveragePool", ["batched_images"], ["image_embeddings"], kernel_shape=[16, 16], strides=[16, 16]
            )
        ],
        "encoder",
        [helper.make_tensor_value_info("batched_images", onnx.TensorProto.FLOAT, [1, 3, 1024, 1024])],
        [helper.make_tensor_value_info("image_embeddings", onnx.TensorProto.FLOAT, [1, 3, 64, 64])],
    )
    encoder = tmp_path / "image_encoder.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), encoder)
    selected = calibration.select_samples(archive, 42, 0, 3)

    data = calibration.prepare_calibration_data(archive, selected, encoder)

    samples = calibration.load_samples(archive, selected)
    assert data["batched_images"].shape == (3, 1024, 1024, 3)
    np.testing.assert_array_equal(data["batched_images"][1], samples[1][0].transpose(1, 2, 0))
    assert data["image_embeddings"].shape == (3, 64, 64, 3)
    np.testing.assert_allclose(data["image_embeddings"][2, 0, 0], samples[2][0][:, :16, :16].mean((1, 2)), rtol=1e-5)
    np.testing.assert_array_equal(data["points"], np.concatenate([prompt["points"] for _, prompt in samples]))


def test_positional_encoding_is_sine_and_cosine_of_the_projected_point(
    load_script: Callable[[str], ModuleType],
) -> None:
    surgery = load_script("surgery")
    gaussian = np.asarray([[0.25, 0.0], [0.0, 0.5]], np.float32)
    # c = 0.5 projects to 0: sine 0 and cosine 1. c = 1 projects to 2*pi*G's rows.
    encoding = surgery.positional_encoding(np.asarray([[0.5, 0.5], [1.0, 0.5]], np.float32), gaussian)

    np.testing.assert_allclose(encoding[0], [0, 0, 1, 1], atol=1e-7)
    np.testing.assert_allclose(encoding[1], [1, 0, 0, 1], atol=1e-6)


def _group_norm(groups: int) -> onnx.ModelProto:
    """A GroupNorm exported as Reshape [N, groups, -1], InstanceNormalization and Reshape back, on a 1x4x3x3 map."""
    initializers = [
        numpy_helper.from_array(np.asarray([1, groups, -1], np.int64), "grouped"),
        numpy_helper.from_array(np.asarray([1, 4, 3, 3], np.int64), "restored"),
        numpy_helper.from_array(np.ones(groups, np.float32), "scale"),
        numpy_helper.from_array(np.zeros(groups, np.float32), "bias"),
    ]
    nodes = [
        helper.make_node("Reshape", ["x", "grouped"], ["flat"]),
        helper.make_node("InstanceNormalization", ["flat", "scale", "bias"], ["normalized"], name="norm", epsilon=1e-5),
        helper.make_node("Reshape", ["normalized", "restored"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "group_norm",
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 4, 3, 3])],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 4, 3, 3])],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def test_only_a_one_group_norm_becomes_global_average_pools(load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")
    x = np.random.default_rng(0).normal(size=(1, 4, 3, 3)).astype(np.float32)
    expected = surgery._session(_group_norm(1)).run(None, {"x": x})[0]

    rewritten = surgery._group_norms_as_pools(_group_norm(1))
    assert "InstanceNormalization" not in {node.op_type for node in rewritten.graph.node}
    np.testing.assert_allclose(surgery._session(rewritten).run(None, {"x": x})[0], expected, atol=1e-5)
    # Two groups normalize each half of the channels apart, so pooling over all of them would give wrong values.
    with pytest.raises(RuntimeError, match="not the one-group normalization"):
        surgery._group_norms_as_pools(_group_norm(2))


@pytest.mark.parametrize(
    ("inputs", "outputs", "message"),
    [
        (["batched_images"], ["image_embeddings"], None),
        (["images"], ["image_embeddings"], "image_encoder inputs"),
        (["batched_images"], ["features"], "image_encoder outputs"),
    ],
)
def test_surgery_requires_the_authors_encoder_interface(
    tmp_path: Path, load_script: Callable[[str], ModuleType], inputs: list[str], outputs: list[str], message: str | None
) -> None:
    surgery = load_script("surgery")
    graph = helper.make_graph(
        [helper.make_node("Identity", inputs, outputs)],
        "encoder",
        [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 3]) for name in inputs],
        [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 3]) for name in outputs],
    )
    onnx.save(helper.make_model(graph), tmp_path / "encoder.onnx")

    if message is None:
        surgery._validate_source(tmp_path / "encoder.onnx", "image_encoder")
    else:
        with pytest.raises(ValueError, match=f"Unsupported EfficientSAM ViT-T graph: {message}"):
            surgery._validate_source(tmp_path / "encoder.onnx", "image_encoder")


def test_the_encoder_compiles_without_afes_simulator_check(
    monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")

    class Config:
        def __init__(self, **options: object) -> None:
            self.options = options

    operations = types.ModuleType("afe.backends.mla.afe_to_n2a_compiler.n2a_compiler_operations")
    networks = types.ModuleType("afe.core.compile_networks")
    operations.MLACompilerConfig = networks.MLACompilerConfig = Config
    monkeypatch.setitem(sys.modules, operations.__name__, operations)
    monkeypatch.setitem(sys.modules, networks.__name__, networks)
    monkeypatch.setattr(sys.modules["afe.core"], "compile_networks", networks, raising=False)

    recipe.skip_simulator_check()
    assert networks.MLACompilerConfig(target="mla").options == {"verify_mlc_files": False, "target": "mla"}
    # A compiler that builds its MLA configuration elsewhere would silently keep the check, so the recipe refuses it.
    networks.MLACompilerConfig = object
    with pytest.raises(RuntimeError, match="revisit the simulator check"):
        recipe.skip_simulator_check()


@pytest.mark.parametrize("precision", ["w8a8", "w16a16"])
def test_the_quantization_recipe_follows_the_precision(
    monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], precision: str
) -> None:
    quantize = load_script("quantize")
    defines = sys.modules["afe.apis.defines"]
    for name in ("quantization_scheme", "bfloat16_scheme", "HistogramMSEMethod", "QuantizationParams"):
        monkeypatch.setattr(defines, name, MagicMock(name=name))
    quantize.quantization_config({"precision": precision, "calibration_bins": 2048})
    if precision == "w8a8":
        assert defines.quantization_scheme.call_args_list == [
            call(asymmetric=True, per_channel=False, bits=8),
            call(asymmetric=False, per_channel=True, bits=8),
        ]
        defines.bfloat16_scheme.assert_not_called()
        schemes = defines.quantization_scheme.return_value
    else:
        defines.quantization_scheme.assert_not_called()
        assert defines.bfloat16_scheme.call_args_list == [call(), call()]
        schemes = defines.bfloat16_scheme.return_value
    # Both precisions calibrate: the decoder's Sin and Cos run as INT8 lookup tables even with BF16 activations.
    defines.HistogramMSEMethod.assert_called_once_with(2048)
    defines.QuantizationParams.assert_called_once_with(
        calibration_method=defines.HistogramMSEMethod.return_value,
        activation_quantization_scheme=schemes,
        weight_quantization_scheme=schemes,
    )
    with pytest.raises(ValueError, match="unsupported precision"):
        quantize.quantization_config({"precision": "w4a8", "calibration_bins": 2048})


@pytest.mark.parametrize("precision", ["w8a8", "w16a16"])
@pytest.mark.parametrize("component_id", ["image_encoder", "prompt_decoder"])
def test_each_compiled_component_must_end_in_its_float32_kernel(
    tmp_path: Path, load_script: Callable[[str], ModuleType], component_id: str, precision: str
) -> None:
    recipe = load_script("compile")

    class Quantized:
        def __init__(self, kernel: str | None = None) -> None:
            self.kernel = kernel

        def compile(self, output_path: str, **options: object) -> None:
            _mpk(Path(output_path) / "model_mpk.tar.gz", component_id, precision, self.kernel)

    archive = recipe.compile_component(Quantized(), tmp_path / "ok", component_id, precision)
    assert archive == tmp_path / "ok" / "model_mpk.tar.gz"
    # Another last kernel hands the application tensors in another format, so the build stops.
    with pytest.raises(RuntimeError, match="output kernel mismatch"):
        recipe.compile_component(Quantized("unpack_transform"), tmp_path / "wrong", component_id, precision)


def test_quantized_outputs_are_matched_by_shape_in_the_onnx_layout(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")
    masks = np.arange(3 * 256 * 256, dtype=np.float32).reshape(1, 256, 256, 3)
    scores = np.asarray([[[0.1, 0.9, 0.2]]], np.float32)

    # The compiler returns its outputs in its own order and four-axis outputs NHWC.
    np.testing.assert_array_equal(
        recipe.select_output([masks, scores], "prompt_decoder", "low_res_masks"), masks.transpose(0, 3, 1, 2)
    )
    assert recipe.select_output([masks, scores], "prompt_decoder", "iou_predictions") is scores
    with pytest.raises(RuntimeError, match="no low_res_masks"):
        recipe.select_output([scores], "prompt_decoder", "low_res_masks")


def test_compile_main_rejects_an_incomplete_invocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    load_script: Callable[[str], ModuleType],
) -> None:
    recipe = load_script("compile")
    models = []
    for name in ("image_encoder.onnx", "prompt_decoder.onnx"):
        (tmp_path / name).write_bytes(b"onnx")
        models += ["--model", str(tmp_path / name)]
    paths = [*models, "--dataset", str(tmp_path), "--fidelity-dataset", str(tmp_path)]
    profile = ["--output-dir", str(tmp_path / "out"), "--build-profile", "w16a16", "--compile-invocation", "w8a8"]
    monkeypatch.setattr(sys, "argv", ["compile.py", *paths, *profile])

    with pytest.raises(SystemExit) as stopped:
        recipe.main()

    assert stopped.value.code == 2
    assert "named after it" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_compile_model_requires_the_calibration_dataset(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    archive = _calibration_archive(tmp_path / "cal.tgz")
    graphs = [tmp_path / "image_encoder.onnx", tmp_path / "prompt_decoder.onnx"]

    with pytest.raises(ValueError, match="pass --dataset"):
        recipe.compile_model(*graphs, "w16a16", None, archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_build_holds_both_components_and_follows_the_onnx(
    compiled: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    outputs = json.loads((compiled / "compile-outputs.json").read_text(encoding="utf-8"))
    assert [item["component_id"] for item in outputs["outputs"]] == list(recipe.COMPONENT_IDS)
    for item in outputs["outputs"]:
        component_id = item["component_id"]
        precision = recipe.component_parameters(recipe.MODEL_DIR, build_profile, component_id)["precision"]
        graph = recipe.COMPONENT_GRAPHS[component_id]
        audit_float32_single_mla_mpk(
            compiled / item["mpk_path"],
            graph["inputs"],
            list(graph["outputs"].values()),
            output_kernel=recipe.OUTPUT_KERNELS[component_id][precision],
        )
    fidelity = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))
    assert [metric["name"] for metric in fidelity["metrics"]] == [recipe.EMBEDDINGS, *recipe.OUTPUTS]
    assert fidelity["samples"] == 5
    # BF16 keeps every output close to the ONNX, and INT8 may drift but not collapse. A broken operator or a collapsed
    # INT8 build shows up as a low cosine, and a failed test leaves the build unpublished.
    floor = 0.99 if build_profile == "w16a16" else 0.95
    assert all(metric["cosine_similarity"] > floor for metric in fidelity["metrics"]), fidelity["metrics"]
