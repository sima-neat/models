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


def test_w8a8_quantizes_the_seeded_cal2017_images_at_the_model_input(
    numbered_coco: Path, tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    # The compiler's data wrappers pass the {input name: batch} mapping through, and the build stops at quantize.
    sys.modules["afe.apis.defines"].InputName.side_effect = str
    sys.modules["sima_utils.data.data_generator"].DataGenerator.side_effect = dict
    sys.modules["afe.core.utils"].convert_data_generator_to_iterable.side_effect = dict
    quantize = recipe.load_model.return_value.quantize
    quantize.side_effect = RuntimeError("stop after quantize")

    with pytest.raises(RuntimeError, match="stop after quantize"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", numbered_coco)

    batches = quantize.call_args.kwargs["calibration_data"]
    assert list(batches) == ["images"]
    images = batches["images"]
    assert images.shape == (20, 640, 640, 3) and images.dtype == np.float32
    # The seeded draw leaves out 2. A fixed prefix would give 0 to 19, and no val2017 number (21 to 24) appears.
    centres = [14, 12, 7, 9, 16, 13, 15, 0, 20, 17, 4, 18, 6, 19, 8, 11, 3, 5, 10, 1]
    assert np.rint(images[:, 320, 320, 2] * 255).astype(int).tolist() == centres
    # Letterboxing scales each 6x4 image to 640x427: fill rows 105 and 533 border sample 14, red first as RGB.
    border = np.rint(images[0, [105, 106, 532, 533], 320] * 255).astype(int).tolist()
    assert border == [[114] * 3, [255, 0, 14], [255, 0, 14], [114] * 3]


def _source_graph(
    load_script: Callable[[str], ModuleType],
    constant_weight: bool = False,
    proto_op: str = "Mul",
) -> onnx.ModelProto:
    """Nine strided Convs at the Ultralytics head names and a SiLU-closed prototype output1, plus an unrelated
    output0 the cut drops."""
    anchors = sum((640 // stride) ** 2 for stride in (8, 16, 32))
    surgery = load_script("surgery")
    helper = onnx.helper
    nodes, initializers = [], []
    for (name, head), shape in zip(surgery.HEADS.items(), surgery.OUTPUT_SHAPES.values()):
        stride = 640 // shape[2]
        weight = np.full((shape[1], 3, stride, stride), 1 / (stride + 1), np.float32)
        if constant_weight and name == "bbox_0":
            nodes.append(helper.make_node("Constant", [], [f"{name}_w"], value=onnx.numpy_helper.from_array(weight)))
        else:
            initializers.append(onnx.numpy_helper.from_array(weight, f"{name}_w"))
        nodes.append(helper.make_node("Conv", ["images", f"{name}_w"], [head], strides=[stride, stride]))
    initializers.append(onnx.numpy_helper.from_array(np.full((32, 3, 4, 4), 0.01, np.float32), "proto_w"))
    nodes.append(helper.make_node("Conv", ["images", "proto_w"], ["proto_conv"], strides=[4, 4]))
    if proto_op == "Mul":
        nodes.append(helper.make_node("Sigmoid", ["proto_conv"], ["proto_gate"]))
        nodes.append(helper.make_node("Mul", ["proto_conv", "proto_gate"], ["output1"]))
    else:
        nodes.append(helper.make_node(proto_op, ["proto_conv"], ["output1"]))
    nodes.append(
        helper.make_node(
            "Constant", [], ["output0"], value=onnx.numpy_helper.from_array(np.zeros((1, 116, anchors), np.float32))
        )
    )
    graph = helper.make_graph(
        nodes,
        "fixture",
        [helper.make_tensor_value_info("images", onnx.TensorProto.FLOAT, [1, 3, 640, 640])],
        [
            helper.make_tensor_value_info("output0", onnx.TensorProto.FLOAT, [1, 116, anchors]),
            helper.make_tensor_value_info("output1", onnx.TensorProto.FLOAT, [1, 32, 160, 160]),
        ],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=10)


def test_surgery_cuts_at_the_nine_raw_heads_and_the_prototypes_in_order(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
) -> None:
    surgery = load_script("surgery")
    source = tmp_path / "source.onnx"
    onnx.save(_source_graph(load_script), source)

    cut = onnx.load(surgery.prepare_model(source, tmp_path / "out"))

    outputs = {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in cut.graph.output}
    heads = [f"{name}_{level}" for name in ("bbox", "class_logit", "mask_coeff") for level in range(3)]
    assert list(outputs) == surgery.OUTPUTS == [*heads, "mask_proto"]
    assert outputs == surgery.OUTPUT_SHAPES
    assert outputs["bbox_0"] == [1, 64, 80, 80] and outputs["class_logit_2"] == [1, 80, 20, 20]
    assert outputs["mask_coeff_2"] == [1, 32, 20, 20] and outputs["mask_proto"] == [1, 32, 160, 160]
    assert [node.op_type for node in cut.graph.node] == ["Conv"] * 10 + ["Sigmoid", "Mul"]


def test_surgery_folds_static_computation_and_preserves_head_values(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    import onnxruntime as ort

    surgery = load_script("surgery")
    model = _source_graph(load_script, constant_weight=True)
    # Different nonzero weights make this a numerical test of the cut and constant folding.
    for index, initializer in enumerate(model.graph.initializer):
        array = onnx.numpy_helper.to_array(initializer)
        initializer.CopyFrom(onnx.numpy_helper.from_array(np.full_like(array, (index + 1) / 100), initializer.name))
    source = tmp_path / "source.onnx"
    onnx.save(model, source)
    expected = onnx.ModelProto()
    expected.CopyFrom(model)
    del expected.graph.output[:]
    expected.graph.output.extend(
        onnx.helper.make_tensor_value_info(head, onnx.TensorProto.FLOAT, shape)
        for head, shape in zip([*surgery.HEADS.values(), "output1"], surgery.OUTPUT_SHAPES.values())
    )
    cut_path = surgery.prepare_model(source, tmp_path / "out")
    cut = onnx.load(cut_path)
    assert not {node.op_type for node in cut.graph.node} & {"Constant", "Shape"}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    providers = ["CPUExecutionProvider"]
    before = ort.InferenceSession(expected.SerializeToString(), sess_options=options, providers=providers)
    after = ort.InferenceSession(str(cut_path), sess_options=options, providers=providers)
    sample = np.random.default_rng(352).uniform(0, 1, surgery.INPUT_SHAPE).astype(np.float32)
    for original, rewritten in zip(before.run(None, {"images": sample}), after.run(None, {"images": sample})):
        np.testing.assert_allclose(rewritten, original, rtol=1e-6, atol=1e-6)


def test_surgery_requires_the_prototype_silu(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")
    source = tmp_path / "source.onnx"
    onnx.save(_source_graph(load_script, proto_op="Relu"), source)

    with pytest.raises(ValueError, match="no SiLU Mul produces output1"):
        surgery.prepare_model(source, tmp_path / "out")


@pytest.mark.parametrize(
    ("profile_id", "calibrates", "per_token"), [("w8a8", True, False), ("w8a16", False, True), ("w16a16", False, False)]
)
def test_quantization_calibrates_only_int8_activations(
    load_script: Callable[[str], ModuleType], profile_id: str, calibrates: bool, per_token: bool
) -> None:
    quantize = load_script("quantize")
    recipe = load_script("compile")
    defines = sys.modules["afe.apis.defines"]
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)

    quantize.quantization_config(parameters)

    defines.QuantizationParams.return_value.with_requantization_mode.assert_called_once_with(
        defines.RequantizationMode.sima
    )
    arguments = defines.QuantizationParams.call_args.kwargs
    assert parameters.get("calibration_samples") == (20 if calibrates else None)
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
