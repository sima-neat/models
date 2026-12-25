"""Check the BlueV3 rewrites on small graphs, then check the converted graphs and every supporting file."""

import hashlib
import json

import numpy as np
import onnx
import pytest
from model_registry.fetch import sha256_file
from model_registry.model import conversion_outputs
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator


@pytest.mark.parametrize("change", ["valid", "entrypoint", "missing", "order"])
def test_conversion_requires_pinned_inputs_in_order(declared_source, load_script, change):
    converter = load_script("convert")
    source = declared_source
    if change == "entrypoint":
        source["entrypoint"] = "onnx/vector_estimator.onnx"
    if change == "missing":
        source["files"].pop()
    if change == "order":
        source["files"].reverse()

    if change == "valid":
        converter.validate_source(source)
    else:
        with pytest.raises(ValueError, match="BlueV3 file set"):
            converter.validate_source(source)


@pytest.mark.parametrize("case", ["valid", "shape", "nan", "absolute", "relative", "silent"])
def test_conversion_requires_close_finite_outputs(load_script, case):
    converter, helpers = load_script("convert"), load_script("utils.convert_helpers")
    reference = np.array([1.0, 0.1])
    if case == "silent":
        reference = np.zeros(2)
    actual = reference.copy()
    if case == "shape":
        actual = actual[:1]
    if case == "nan":
        actual[0] = np.nan
    if case == "absolute":
        actual[0] += 1e-4
    if case == "relative":
        actual[0] += 2e-5

    if case == "valid":
        assert helpers.check_output(reference, actual, "test", converter.TOLERANCE) == 0
    else:
        with pytest.raises(ValueError, match="test"):
            helpers.check_output(reference, actual, "test", converter.TOLERANCE)


def _attention(equations):
    """Relative-position attention scores and context, as the pinned text models compute them."""
    scores, context = equations
    nodes = [
        helper.make_node("Einsum", ["query", "table"], ["scores"], name="/attn/Einsum", equation=scores),
        helper.make_node("Einsum", ["scores", "table"], ["context"], name="/attn/Einsum_1", equation=context),
    ]
    inputs = [
        helper.make_tensor_value_info("query", TensorProto.FLOAT, [1, 2, 5, 3]),
        helper.make_tensor_value_info("table", TensorProto.FLOAT, [5, 5, 3]),
    ]
    outputs = [helper.make_tensor_value_info("context", TensorProto.FLOAT, [1, 2, 5, 3])]
    return helper.make_model(
        helper.make_graph(nodes, "attention", inputs, outputs), opset_imports=[helper.make_opsetid("", 17)]
    )


def test_text_attention_einsums_become_equal_matmuls(load_script):
    surgery = load_script("surgery")
    equations = ("bhld,ljd->bhlj", "bhlj,ljd->bhld")
    rng = np.random.default_rng(0)
    feeds = {"query": rng.random((1, 2, 5, 3), np.float32), "table": rng.random((5, 5, 3), np.float32)}
    (expected,) = ReferenceEvaluator(_attention(equations)).run(None, feeds)

    rewritten = surgery._text_model(_attention(equations), attention_layers=1)

    assert {node.op_type for node in rewritten.graph.node} == {"Transpose", "MatMul"}
    (actual,) = ReferenceEvaluator(rewritten).run(None, feeds)
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
    with pytest.raises(ValueError, match="attention layers"):
        surgery._text_model(_attention(equations), attention_layers=2)
    with pytest.raises(ValueError, match="unexpected Einsum"):
        surgery._text_model(_attention(("bhld,jld->bhlj", equations[1])), attention_layers=1)


def _evaluate(nodes, constants, feeds, output):
    inputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, data.shape) for name, data in feeds.items()]
    outputs = [helper.make_tensor_value_info(output, TensorProto.FLOAT, None)]
    graph = helper.make_graph(nodes, "fixture", inputs, outputs, constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    return ReferenceEvaluator(model).run(None, feeds)[0]


@pytest.mark.parametrize("length", [1, 53, 192])
def test_edge_padding_replicates_the_last_valid_frame_for_the_full_tail(load_script, length):
    surgery = load_script("surgery")
    nodes = [helper.make_node(op, [], [op], name=f"/vf/block/{op}") for op in ("GatherElements", "Pad")]
    source = helper.make_model(helper.make_graph(nodes, "source", [], []))
    vector = surgery.VectorField(source)
    vector.shared_inputs()
    output = vector.pad("block", "activation", 2)
    values = np.arange(192, dtype=np.float32).reshape(1, 1, 1, 192) + 1
    mask = (values <= length).astype(np.float32)
    feeds = {"activation": values * mask, "latent_mask": mask}

    actual = _evaluate(vector.nodes, vector.initializers, feeds, output)

    expected = np.pad(values[..., :length], ((0, 0), (0, 0), (0, 0), (2, 194 - length)), mode="edge")
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("right", [0, 1])
def test_vocoder_replicates_only_the_first_frame_and_rejects_lookahead(load_script, right):
    surgery = load_script("surgery")
    weights = {"pads": numpy_helper.from_array(np.array([0, 0, 3, 0, 0, right], np.int64))}
    pad = helper.make_node("Pad", ["x", "pads"], ["y"], name="causal", mode="edge")
    if right:
        with pytest.raises(ValueError, match="left edge padding"):
            surgery._causal_pad(pad, weights)
        return
    constants = [
        numpy_helper.from_array(np.array([value], np.int64), key)
        for key, value in (("start", 0), ("end", 1), ("axis", 3), ("step", 1))
    ]
    values = np.array([[[[4, 3, 2, 1]]]], np.float32)

    actual = _evaluate(surgery._causal_pad(pad, weights), constants, {"x": values}, "y")

    np.testing.assert_array_equal(actual, [[[[4, 4, 4, 4, 3, 2, 1]]]])


def test_vocoder_embedding_keeps_the_temporal_shuffle_order(load_script):
    surgery = load_script("surgery")
    latent = np.arange(144 * 2, dtype=np.float32).reshape(1, 144, 1, 2)
    filters = np.arange(24 * 7, dtype=np.float32).reshape(1, 24, 7) % 17
    weights = {"filters": numpy_helper.from_array(filters, "filters")}
    shuffle = helper.make_node("DepthToSpace", ["x"], ["rows"], blocksize=6, mode="CRD")
    embed = helper.make_node(
        "Conv", ["rows", "filters"], ["y"], name="/voc/embed/net/Conv", group=1, pads=[0, 0], strides=[1], dilations=[1]
    )

    conv = surgery._lift_conv(embed, weights)
    actual = _evaluate([shuffle, conv], list(weights.values()), {"x": latent}, "y")

    original = latent.reshape(24, 6, 2).transpose(0, 2, 1).reshape(24, 12)
    windows = np.lib.stride_tricks.sliding_window_view(original, 7, axis=1)
    expected = np.einsum("ctk,ock->ot", windows, filters)
    np.testing.assert_array_equal(actual, expected[None, :, None, :])


def test_rotary_attention_rotates_each_head_by_the_supplied_angle(load_script):
    surgery = load_script("surgery")
    vector = surgery.VectorField(helper.make_model(helper.make_graph([], "source", [], [])))
    output = vector.rotary("rotation", "query", "sin", "cos")
    query = np.arange(64 * 2, dtype=np.float32).reshape(1, 64, 2, 1)
    sin = np.ones((1, 32, 1, 1), np.float32)

    actual = _evaluate(vector.nodes, vector.initializers, {"query": query, "sin": sin, "cos": sin * 0}, output)

    np.testing.assert_array_equal(actual, np.concatenate([-query[:, 32:], query[:, :32]], axis=1))


def test_rotary_tables_are_selected_by_independent_prefix_lengths(load_script):
    runtime = load_script("runtime_inputs")
    table = np.broadcast_to(np.arange(192, dtype=np.float32)[:, None, None, None, None], runtime.ROPE_BANK_SHAPE)
    latent_mask = np.arange(192) < 12
    text_mask = np.arange(192) < 192

    packed = runtime.pack_rope_input(table, latent_mask, text_mask)

    np.testing.assert_array_equal(packed[:, :64], table[11])
    np.testing.assert_array_equal(packed[:, 64:], table[191])
    latent_mask[5] = False
    with pytest.raises(ValueError, match="prefix"):
        runtime.pack_rope_input(table, latent_mask, text_mask)


def _shapes(values):
    return {value.name: tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim) for value in values}


def test_converted_graphs_and_runtime_assets(model_dir, converted, load_script, declared_source):
    surgery = load_script("surgery")
    runtime = load_script("runtime_inputs")
    paths = [converted.with_name(name) for name in conversion_outputs(model_dir)]
    vector, vocoder, tables, duration, encoder, voice, vocab, english, scorer, scorer_vocab = paths
    assert vector == converted

    for path, inputs, outputs in (
        (vector, surgery.COMPILED_INPUT_SHAPES, surgery.COMPILED_OUTPUT_SHAPES),
        (vocoder, surgery.VOCODER_INPUTS, surgery.VOCODER_OUTPUTS),
    ):
        graph = onnx.load(path)
        onnx.checker.check_model(graph, full_check=True)
        assert [(op.domain, op.version) for op in graph.opset_import] == [("", 17)]
        assert list(_shapes(graph.graph.input).items()) == list(inputs.items())
        assert _shapes(graph.graph.output) == outputs
        assert not {node.op_type for node in graph.graph.node} & {"GatherElements", "Sin", "Cos"}
        assert all(attr.s != b"edge" for node in graph.graph.node if node.op_type == "Pad" for attr in node.attribute)

    expected_shapes = {
        runtime.ROPE_TABLE_KEY: runtime.ROPE_BANK_SHAPE,
        "time_frequencies": (32,),
        "conditional_style_key": (1, 50, 256),
        "unconditional_style_value": (1, 50, 256),
        "unconditional_style_key": (1, 50, 256),
        "unconditional_text": (1, 256, 1),
    }
    with np.load(tables) as data:
        assert {key: data[key].shape for key in data.files} == expected_shapes
        for key in data.files:
            assert data[key].dtype == np.float32 and np.isfinite(data[key]).all(), key

    pins = {item["path"].split("/")[-1]: item["sha256"] for item in declared_source["files"]}
    for path in (voice, vocab, scorer, scorer_vocab):
        assert sha256_file(path)[0] == pins[path.name]
    for path in (duration, encoder):
        graph = onnx.load(path)
        onnx.checker.check_model(graph, full_check=True)
        assert "Einsum" not in {node.op_type for node in graph.graph.node}
    assert np.shape(json.loads(voice.read_text())["style_ttl"]["data"]) == (1, 50, 256)
    assert set(runtime.CHECK_PHONEMES) <= json.loads(vocab.read_text())["char_to_id"].keys()
    assert json.loads(scorer_vocab.read_text())["<pad>"] == 0
    with np.load(english) as data:
        assert set(data.files) == {"en.lex", "en.g2p", "en-large.g2p"}
        for key in data.files:
            assert data[key].dtype == np.uint8 and hashlib.sha256(data[key].tobytes()).hexdigest() == pins[key]
