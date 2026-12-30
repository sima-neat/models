"""Verify the upstream source, the cut at the nine raw heads and conversion's numerical guard."""

from urllib.parse import urlsplit

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version

OPSET = onnx_opset_version()
UPSTREAM_REVISION = "b984b4b775b2c4dced95c1eadd195a5c7d32a60b"


def _source_graph(load_script, permutation=(0, 2, 3, 1)):
    """Upstream's test-phase tail on strided Convs: each head moved channels-last, flattened and joined by level."""
    surgery = load_script("surgery")
    helper = onnx.helper
    nodes, initializers = [], []
    joined = {}
    for source_output, (module, values) in zip(surgery.SOURCE_OUTPUT_SHAPES, reversed(surgery.HEAD_MODULES.values())):
        initializers.append(onnx.numpy_helper.from_array(np.array([1, -1, values], np.int64), f"{module}_shape"))
        flat = []
        for level, stride in enumerate(surgery.STRIDES):
            weight = np.full((surgery.ANCHORS_PER_CELL * values, 3, stride, stride), level + 1, np.float32)
            initializers.append(onnx.numpy_helper.from_array(weight, f"{module}.{level}.conv1x1.weight"))
            head = f"{module}_{level}"
            nodes += [
                helper.make_node("Conv", ["image", f"{module}.{level}.conv1x1.weight"], [head], strides=[stride] * 2),
                helper.make_node("Transpose", [head], [f"{head}_last"], perm=list(permutation)),
                helper.make_node("Reshape", [f"{head}_last", f"{module}_shape"], [f"{head}_flat"]),
            ]
            flat.append(f"{head}_flat")
        joined[source_output] = flat
    # BboxHead feeds boxes, ClassHead feeds scores through a softmax, and LandmarkHead feeds landmarks.
    nodes += [
        helper.make_node("Concat", joined["boxes"], ["boxes"], axis=1),
        helper.make_node("Concat", joined["scores"], ["logits"], axis=1),
        helper.make_node("Softmax", ["logits"], ["scores"], axis=-1),
        helper.make_node("Concat", joined["landmarks"], ["landmarks"], axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "fixture",
        [helper.make_tensor_value_info(surgery.INPUT, onnx.TensorProto.FLOAT, surgery.INPUT_SHAPE)],
        [
            helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
            for name, shape in surgery.SOURCE_OUTPUT_SHAPES.items()
        ],
        initializers,
    )

    # onnxsim's checker reads up to IR version 13, older than the default of the ONNX the tests may run with.
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=10)


def test_surgery_cuts_at_the_nine_raw_heads_coarsest_level_first(tmp_path, load_script):
    surgery = load_script("surgery")
    source = tmp_path / "source.onnx"
    onnx.save(_source_graph(load_script), source)

    cut = onnx.load(surgery.prepare_model(source, tmp_path / "out"))

    outputs = {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in cut.graph.output}
    roles = ["landmarks", "bbox", "class_logit"]
    assert list(outputs) == surgery.OUTPUTS == [f"{role}_{level}" for role in roles for level in (2, 1, 0)]
    assert outputs == surgery.OUTPUT_SHAPES
    assert outputs["landmarks_2"] == [1, 20, 20, 20] and outputs["class_logit_0"] == [1, 80, 80, 4]
    assert sorted(node.op_type for node in cut.graph.node) == ["Conv"] * 9 + ["Transpose"] * 9


def test_surgery_rejects_heads_upstream_did_not_move_channels_last(tmp_path, load_script):
    surgery = load_script("surgery")
    source = tmp_path / "source.onnx"
    onnx.save(_source_graph(load_script, permutation=(0, 3, 2, 1)), source)

    with pytest.raises(ValueError, match="Unsupported RetinaFace graph: Transpose after"):
        surgery.prepare_model(source, tmp_path / "out")


@pytest.mark.parametrize("case", ["valid", "shape", "nan", "changed", "levels swapped"])
def test_raw_heads_must_rebuild_the_official_predictions(case, load_script):
    converter = load_script("convert")
    helpers = load_script("utils.convert_helpers")
    surgery = load_script("surgery")
    tolerance = {"rtol": converter.RTOL, "atol": converter.ATOL}
    rng = np.random.default_rng(443)
    heads = {name: rng.normal(size=shape).astype(np.float32) for name, shape in surgery.OUTPUT_SHAPES.items()}
    # Upstream joins each head finest level first, one row per anchor, and turns the class logits into probabilities.
    rows = {
        role: np.concatenate([heads[f"{role}_{level}"].reshape(1, -1, values) for level in (0, 1, 2)], axis=1)
        for role, values in (("bbox", 4), ("class_logit", 2), ("landmarks", 10))
    }
    exponentials = np.exp(rows["class_logit"])
    expected = {
        "boxes": rows["bbox"],
        "scores": exponentials / exponentials.sum(axis=-1, keepdims=True),
        "landmarks": rows["landmarks"],
    }

    if case == "valid":
        assert helpers.compare_with_upstream(expected, heads, **tolerance) < converter.ATOL
        return
    if case == "shape":
        expected["boxes"] = expected["boxes"][:, :-1]
    elif case == "nan":
        heads["landmarks_0"][0, 0, 0, 0] = np.nan
    elif case == "changed":
        heads["bbox_1"][0, 0, 0, 0] += 1
    else:
        heads["class_logit_0"], heads["class_logit_2"] = heads["class_logit_2"], heads["class_logit_0"]

    with pytest.raises((ValueError, AssertionError)):
        helpers.compare_with_upstream(expected, heads, **tolerance)


def test_source_is_the_mirrored_checkpoint_with_the_upstream_network_code(declared_source, load_script):
    converter = load_script("convert")
    checkpoint, *code = declared_source["files"]

    assert checkpoint["uri"].startswith("hf://models/leonelhs/facexlib@")
    assert checkpoint["sha256"] == "2979b33ffafda5d74b6948cd7a5b9a7a62f62b949cef24e95fd15d2883a65220"
    for member in code:
        uri = urlsplit(member["uri"])
        assert (uri.scheme, uri.netloc) == ("https", "raw.githubusercontent.com")
        assert uri.path == f"/biubug6/Pytorch_Retinaface/{UPSTREAM_REVISION}/{member['path']}"
    converter.validate_source(declared_source)
    with pytest.raises(ValueError, match="Expected the upstream file set"):
        converter.validate_source({**declared_source, "files": declared_source["files"][:1]})


def test_converted_graph_is_cut_at_the_nine_raw_heads(converted, load_script):
    surgery = load_script("surgery")
    model = onnx.load(converted)
    onnx.checker.check_model(model, full_check=True)

    def shapes(values):
        return {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in values}

    assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", OPSET)]
    assert shapes(model.graph.input) == {surgery.INPUT: surgery.INPUT_SHAPE}
    assert list(shapes(model.graph.output).items()) == list(surgery.OUTPUT_SHAPES.items())
