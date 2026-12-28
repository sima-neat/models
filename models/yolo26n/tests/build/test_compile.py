from __future__ import annotations

import io
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_utils.compile import audit_float32_single_mla_mpk

OPSET = onnx_opset_version()


def test_calibration_returns_the_seeded_cal2017_images_without_the_compiler(
    numbered_coco: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in [name for name in sys.modules if name.partition(".")[0] in {"afe", "sima_utils"}]:
        monkeypatch.setitem(sys.modules, name, None)

    images = load_script("calibration").prepare_calibration_data(numbered_coco, 20)

    assert images.shape == (20, 640, 640, 3) and images.dtype == np.float32
    # The seeded draw leaves out 2. A fixed prefix would give 0 to 19, and no val2017 number (21 to 24) appears.
    centres = [14, 12, 7, 9, 16, 13, 15, 0, 20, 17, 4, 18, 6, 19, 8, 11, 3, 5, 10, 1]
    assert np.rint(images[:, 320, 320, 2] * 255).astype(int).tolist() == centres
    # Letterboxing scales each 6x4 image to 640x427: fill rows 105 and 533 border sample 14, red first as RGB.
    border = np.rint(images[0, [105, 106, 532, 533], 320] * 255).astype(int).tolist()
    assert border == [[114] * 3, [255, 0, 14], [255, 0, 14], [114] * 3]


def test_w8a8_quantizes_the_calibration_images_at_the_model_input(
    numbered_coco: Path, tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    # The compiler's data wrappers pass the {input name: batch} mapping through; the build stops at quantize.
    sys.modules["afe.apis.defines"].InputName.side_effect = str
    sys.modules["sima_utils.data.data_generator"].DataGenerator.side_effect = dict
    sys.modules["afe.core.utils"].convert_data_generator_to_iterable.side_effect = dict
    quantize = recipe.load_model.return_value.quantize
    quantize.side_effect = RuntimeError("stop after quantize")

    with pytest.raises(RuntimeError, match="stop after quantize"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", numbered_coco)

    batches = quantize.call_args.kwargs["calibration_data"]
    assert list(batches) == ["images"]
    expected = load_script("calibration").prepare_calibration_data(numbered_coco, 20)
    np.testing.assert_array_equal(batches["images"], expected, strict=True)


def _source_graph(load_script: Callable[[str], ModuleType], constant_weight: bool = False) -> onnx.ModelProto:
    """Six strided Convs at the Ultralytics head names, plus an unrelated output0 the cut drops."""
    surgery = load_script("surgery")
    helper = onnx.helper
    nodes, initializers = [], []
    for (name, head), shape in zip(surgery.HEADS.items(), surgery.OUTPUT_SHAPES.values()):
        stride = 640 // shape[2]
        weight = np.zeros((shape[1], 3, stride, stride), np.float32)
        if constant_weight and name == "bbox_0":
            nodes.append(helper.make_node("Constant", [], [f"{name}_w"], value=onnx.numpy_helper.from_array(weight)))
        else:
            initializers.append(onnx.numpy_helper.from_array(weight, f"{name}_w"))
        nodes.append(helper.make_node("Conv", ["images", f"{name}_w"], [head], strides=[stride, stride]))
    nodes.append(
        helper.make_node(
            "Constant", [], ["output0"], value=onnx.numpy_helper.from_array(np.zeros((1, 300, 6), np.float32))
        )
    )
    graph = helper.make_graph(
        nodes,
        "fixture",
        [helper.make_tensor_value_info("images", onnx.TensorProto.FLOAT, [1, 3, 640, 640])],
        [helper.make_tensor_value_info("output0", onnx.TensorProto.FLOAT, [1, 300, 6])],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])


def test_surgery_cuts_at_the_six_raw_heads_in_order(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")
    source = tmp_path / "source.onnx"
    onnx.save(_source_graph(load_script), source)

    cut = onnx.load(surgery.prepare_model(source, tmp_path / "out"))

    outputs = {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in cut.graph.output}
    assert list(outputs) == surgery.OUTPUTS == [f"bbox_{i}" for i in range(3)] + [f"class_logit_{i}" for i in range(3)]
    assert outputs == surgery.OUTPUT_SHAPES
    assert outputs["bbox_0"] == [1, 4, 80, 80] and outputs["class_logit_2"] == [1, 80, 20, 20]
    assert [node.op_type for node in cut.graph.node] == ["Conv"] * 6


def test_surgery_requires_a_folded_source(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")
    source = tmp_path / "source.onnx"
    onnx.save(_source_graph(load_script, constant_weight=True), source)

    with pytest.raises(ValueError, match="fold the source with onnxsim first"):
        surgery.prepare_model(source, tmp_path / "out")


INT8_ACTIVATIONS = {"asymmetric": True, "per_channel": False, "bits": 8}
INT8_WEIGHTS = {"asymmetric": False, "per_channel": True, "bits": 8}


@pytest.mark.parametrize(
    ("profile_id", "calibrates", "per_token", "activations", "weights"),
    [
        ("w8a8", True, False, INT8_ACTIVATIONS, INT8_WEIGHTS),
        ("w8a16", False, True, "bfloat16", INT8_WEIGHTS),
        ("w16a16", False, False, "bfloat16", "bfloat16"),
    ],
)
def test_quantization_calibrates_only_int8_activations(
    load_script: Callable[[str], ModuleType],
    profile_id: str,
    calibrates: bool,
    per_token: bool,
    activations: dict | str,
    weights: dict | str,
) -> None:
    quantize = load_script("quantize")
    recipe = load_script("compile")
    defines = sys.modules["afe.apis.defines"]
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)
    # Each scheme stands for its own arguments, so the test tells the activation and weight formats apart.
    defines.quantization_scheme.side_effect = lambda **scheme: scheme
    defines.bfloat16_scheme.side_effect = lambda: "bfloat16"

    quantize.quantization_config(parameters)

    arguments = defines.QuantizationParams.call_args.kwargs
    assert parameters.get("calibration_samples") == (20 if calibrates else None)
    assert arguments["activation_quantization_scheme"] == activations
    assert arguments["weight_quantization_scheme"] == weights
    calibration = defines.HistogramMSEMethod.return_value if calibrates else defines.SkipCalibration.return_value
    assert arguments["calibration_method"] is calibration
    assert arguments.get("per_token_quant", False) is per_token
    if calibrates:
        defines.HistogramMSEMethod.assert_called_once_with(2048)
        assert arguments["biascorr_type"] is defines.BiasCorrectionType.REGULAR


def test_the_int8_build_requires_a_calibration_dataset_before_writing(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValueError, match="w8a8 requires --dataset"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", None)

    with pytest.raises(ValueError, match="cannot select 20 calibration images from 0 cal2017 images"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", tmp_path)

    assert not (tmp_path / "out").exists()


def test_a_failed_audit_publishes_no_mpk(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")

    def compile(output_path: str, log_level: int) -> None:
        # An MPK whose manifest has no MLA segment, as a fallback to the host would leave.
        manifest = b"{}"
        Path(output_path).mkdir()
        with tarfile.open(Path(output_path) / "model_mpk.tar.gz", "w:gz") as stream:
            info = tarfile.TarInfo("model_mpk.json")
            info.size = len(manifest)
            stream.addfile(info, io.BytesIO(manifest))

    recipe.load_model.return_value.quantize.return_value.compile.side_effect = compile

    with pytest.raises(RuntimeError, match="invalid MPK"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w16a16", None)

    assert list((tmp_path / "out" / "model").iterdir()) == []


def test_compiled_build_holds_one_audited_mpk(
    compiled: Path, model_dir: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    archives = sorted((compiled / "model").glob("*_mpk.tar.gz"))

    assert [archive.name for archive in archives] == [f"{model_dir.name}_{build_profile}_mpk.tar.gz"]
    surgery = load_script("surgery")
    audit_float32_single_mla_mpk(
        archives[0], {surgery.INPUT: surgery.INPUT_SHAPE}, [surgery.OUTPUT_SHAPES[name] for name in surgery.OUTPUTS]
    )
