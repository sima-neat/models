"""Check raw-head surgery, BGR pixel-space calibration, and the compiled interface."""

import io
import sys
import tarfile
from pathlib import Path

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_utils.compile import audit_float32_single_mla_mpk

OPSET = onnx_opset_version()


def source_graph(surgery):
    helper = onnx.helper
    nodes, weights = [], []
    for index, ((name, weight), shape) in enumerate(zip(surgery.HEADS.items(), surgery.OUTPUT_SHAPES.values())):
        stride = surgery.IMAGE_SIZE // shape[2]
        weights.append(
            onnx.numpy_helper.from_array(np.full((shape[1], 3, 1, 1), (index + 1) / 100, np.float32), weight)
        )
        nodes.append(helper.make_node("Conv", [surgery.INPUT, weight], ["raw_" + name], strides=[stride, stride]))
        if "logit" in name:
            nodes.append(helper.make_node("Sigmoid", ["raw_" + name], ["prob_" + name]))
    nodes.append(
        helper.make_node(
            "Constant",
            [],
            ["predictions"],
            value=onnx.numpy_helper.from_array(np.zeros(surgery.SOURCE_OUTPUT_SHAPES["predictions"], np.float32)),
        )
    )
    graph = helper.make_graph(
        nodes,
        "fixture",
        [helper.make_tensor_value_info(surgery.INPUT, onnx.TensorProto.FLOAT, surgery.INPUT_SHAPE)],
        [
            helper.make_tensor_value_info(
                "predictions", onnx.TensorProto.FLOAT, surgery.SOURCE_OUTPUT_SHAPES["predictions"]
            )
        ],
        weights,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=10)


def test_surgery_preserves_raw_values_and_interleaves_heads(tmp_path, load_script):
    import onnxruntime as ort

    surgery = load_script("surgery")
    graph = source_graph(surgery)
    source = tmp_path / "source.onnx"
    onnx.save(graph, source)
    rewritten = surgery.prepare_model(source, tmp_path / "out")
    cut = onnx.load(rewritten)
    assert [value.name for value in cut.graph.output] == surgery.OUTPUTS
    assert surgery.OUTPUTS == [f"{role}_{i}" for i in range(3) for role in ("bbox", "objectness_logit", "class_logit")]
    assert [node.op_type for node in cut.graph.node] == ["Conv"] * 9
    del graph.graph.output[:]
    graph.graph.output.extend(
        onnx.helper.make_tensor_value_info("raw_" + name, onnx.TensorProto.FLOAT, shape)
        for name, shape in surgery.OUTPUT_SHAPES.items()
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    a = ort.InferenceSession(graph.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(str(rewritten), sess_options=options, providers=["CPUExecutionProvider"])
    inputs = {surgery.INPUT: np.random.default_rng(443).uniform(0, 255, surgery.INPUT_SHAPE).astype(np.float32)}
    for expected, actual in zip(a.run(None, inputs), b.run(None, inputs)):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_surgery_rejects_a_missing_prediction_head(tmp_path, load_script):
    surgery = load_script("surgery")
    graph = source_graph(surgery)
    graph.graph.initializer[0].name = "other.weight"
    graph.graph.node[0].input[1] = "other.weight"
    path = tmp_path / "model.onnx"
    onnx.save(graph, path)
    with pytest.raises(ValueError, match="prediction Conv"):
        surgery.prepare_model(path, tmp_path / "out")


def test_w8a8_quantizes_the_seeded_cal2017_images_at_the_model_input(numbered_coco, tmp_path, load_script):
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
    images = batches["images"]
    assert images.shape == (20, 640, 640, 3) and images.dtype == np.float32
    # The seeded draw leaves out 2; a fixed prefix would give 0 to 19, and no val2017 number (21 to 24) appears.
    centres = [14, 12, 7, 9, 16, 13, 15, 0, 20, 17, 4, 18, 6, 19, 8, 11, 3, 5, 10, 1]
    assert images[:, 320, 320, 0].tolist() == centres
    # Letterboxing scales each 6x4 image to 640x427: fill rows 105 and 533 border sample 14, kept as BGR in [0, 255].
    assert images[0, [105, 106, 532, 533], 320].tolist() == [[114] * 3, [14, 0, 255], [14, 0, 255], [114] * 3]


def test_int8_quantization_calibrates_with_histogram_mse(load_script):
    quantize = load_script("quantize")
    recipe = load_script("compile")
    defines = sys.modules["afe.apis.defines"]
    parameters = recipe.component_parameters(recipe.MODEL_DIR, "w8a8", recipe.COMPONENT_ID)

    quantize.quantization_config(parameters)

    defines.QuantizationParams.return_value.with_requantization_mode.assert_called_once_with(
        defines.RequantizationMode.sima
    )
    arguments = defines.QuantizationParams.call_args.kwargs
    assert parameters["calibration_samples"] == 20
    defines.HistogramMSEMethod.assert_called_once_with(2048)
    assert arguments["calibration_method"] is defines.HistogramMSEMethod.return_value
    assert arguments["biascorr_type"] is defines.BiasCorrectionType.REGULAR


def test_the_int8_build_requires_a_calibration_dataset_before_writing(tmp_path, load_script):
    recipe = load_script("compile")

    with pytest.raises(ValueError, match="w8a8 requires --dataset"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", None)

    assert not (tmp_path / "out").exists()


def test_a_failed_audit_publishes_no_mpk(tmp_path, monkeypatch, load_script):
    recipe = load_script("compile")
    monkeypatch.setattr(recipe, "prepare_calibration_data", lambda dataset, count: None)

    def compile(output_path, log_level):
        # An MPK whose manifest has no MLA segment, as a fallback to the host would leave.
        manifest = b"{}"
        Path(output_path).mkdir()
        with tarfile.open(Path(output_path) / "model_mpk.tar.gz", "w:gz") as stream:
            info = tarfile.TarInfo("model_mpk.json")
            info.size = len(manifest)
            stream.addfile(info, io.BytesIO(manifest))

    recipe.load_model.return_value.quantize.return_value.compile.side_effect = compile

    with pytest.raises(RuntimeError, match="invalid MPK"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", tmp_path / "coco.tgz")

    assert list((tmp_path / "out" / "model").iterdir()) == []


def test_real_compiled_component_has_the_declared_interface(compiled, load_script):
    archives = list(compiled.rglob("*_mpk.tar.gz"))
    assert len(archives) == 1
    surgery = load_script("surgery")
    audit_float32_single_mla_mpk(
        archives[0], {surgery.INPUT: surgery.INPUT_SHAPE}, [surgery.OUTPUT_SHAPES[name] for name in surgery.OUTPUTS]
    )
