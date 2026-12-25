import hashlib
from pathlib import Path

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model
from model_utils.onnx_graph import validate_export

OPSET = onnx_opset_version()
DETECTOR_OUTPUTS = {f"bbox_dfl_s{stride}": [1, 64, 640 // stride, 640 // stride] for stride in (8, 16, 32)} | {
    f"class_prob_s{stride}": [1, 80, 640 // stride, 640 // stride] for stride in (8, 16, 32)
}


def shapes(values):
    return {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in values}


def test_converted_files_are_the_graphs_and_prompt_assets_the_build_reads(
    converted: Path, model_dir: Path, load_script
):
    surgery = load_script("surgery")
    first, *others = conversion_outputs(model_dir)
    assert converted.name == first == surgery.TEXT_ENCODER_GRAPH
    assert all(converted.with_name(name).is_file() for name in others)
    rows = surgery.CALIBRATION_PROMPT_ROWS
    calibration_inputs = {name: [*shape[:2], rows, shape[3]] for name, shape in surgery.TEXT_INPUTS.items()}
    for name, inputs, outputs in (
        (surgery.TEXT_ENCODER_GRAPH, surgery.TEXT_INPUTS, {"text_embeddings": [1, 512, 1, 1]}),
        (surgery.DETECTOR_GRAPH, surgery.DETECTOR_INPUTS, DETECTOR_OUTPUTS),
        (surgery.TEXT_CALIBRATION_GRAPH, calibration_inputs, {"text_embeddings": [1, 512, rows, 1]}),
    ):
        graph = onnx.load(converted.with_name(name))
        onnx.checker.check_model(graph)
        assert [(opset.domain, opset.version) for opset in graph.opset_import] == [("", OPSET)]
        assert shapes(graph.graph.input) == {key: list(value) for key, value in inputs.items()}
        assert list(shapes(graph.graph.output).items()) == list(outputs.items())

    source = load_model(model_dir)["conversion"]["default"]["source"]
    pin = next(item for item in source["files"] if item["path"] == "tokenizer/tokenizer.json")
    data = converted.with_name(surgery.TOKENIZER_FILE).read_bytes()
    assert (hashlib.sha256(data).hexdigest(), len(data)) == (pin["sha256"], pin["size_bytes"])
    table = np.load(converted.with_name(surgery.TOKEN_TABLE_FILE), allow_pickle=False)
    assert table.dtype == np.float32 and table.shape == (49408, 512) and np.isfinite(table).all()


def test_converted_detector_takes_the_mixed_profile_marks_on_a_copy(converted: Path, load_script):
    surgery, quantize = load_script("surgery"), load_script("quantize")
    detector = converted.with_name(surgery.DETECTOR_GRAPH)
    published = detector.read_bytes()
    assert not any(node.domain == "ai.sima" for node in onnx.load(detector).graph.node)

    marked = quantize.apply_mixed_precision(onnx.load(detector), "w16a16_w8a8_mixed")

    precisions = [
        attribute.s
        for node in marked.graph.node
        if node.op_type == "AnnotatePrecision"
        for attribute in node.attribute
        if attribute.name == "precision"
    ]
    assert precisions.count(b"bfloat16") > 1 and b"int8" in precisions
    assert detector.read_bytes() == published


def test_source_must_be_the_pinned_checkpoint_and_tokenizer(model_dir: Path, load_script):
    converter = load_script("convert")
    source = load_model(model_dir)["conversion"]["default"]["source"]
    converter.validate_source(source)

    without_tokenizer = {
        **source,
        "files": [item for item in source["files"] if item["path"] != "tokenizer/tokenizer.json"],
    }
    other_checkpoint = {**source, "entrypoint": "yolo_world_v2_s.pth"}
    for changed in (without_tokenizer, other_checkpoint):
        with pytest.raises(ValueError, match="the source must be the YOLO-World v2 M checkpoint"):
            converter.validate_source(changed)


@pytest.mark.parametrize("case", ["valid", "opset", "order", "shape"])
def test_export_must_have_the_declared_interface(tmp_path: Path, load_script, case: str):
    helpers = load_script("utils.convert_helpers")
    helper = onnx.helper
    name = "text_encoder.onnx"
    expected_inputs, expected_outputs = helpers.INTERFACES[name]
    actual_outputs = (
        {"text_embeddings": [1, 512]} if case == "shape" else {k: list(v) for k, v in expected_outputs.items()}
    )
    inputs = [
        helper.make_tensor_value_info(key, onnx.TensorProto.FLOAT, list(shape))
        for key, shape in expected_inputs.items()
    ]
    outputs = [
        helper.make_tensor_value_info(key, onnx.TensorProto.FLOAT, shape) for key, shape in actual_outputs.items()
    ]
    if case == "order":
        inputs.reverse()
    opset = helper.make_opsetid("", OPSET + 1 if case == "opset" else OPSET)
    graph = helper.make_graph(
        [helper.make_node("Identity", ["token_embeddings"], ["text_embeddings"])], "fixture", inputs, outputs
    )
    onnx.save(helper.make_model(graph, opset_imports=[opset], ir_version=10), tmp_path / name)

    if case == "valid":
        validate_export(tmp_path / name, expected_inputs, expected_outputs)
    else:
        with pytest.raises(ValueError):
            validate_export(tmp_path / name, expected_inputs, expected_outputs)
