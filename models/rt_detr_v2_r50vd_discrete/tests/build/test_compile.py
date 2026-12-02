"""Precision-profile, graph-rewrite and installed artifact contracts for RT-DETRv2 R50vd."""

from __future__ import annotations

import copy
import io
import json
import sys
from unittest.mock import MagicMock

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model
from PIL import Image

OPSET = onnx_opset_version()
TOKENS, WIDTH = 8400, 256


@pytest.fixture
def compiler(load_script):
    return load_script("compile")


@pytest.fixture
def surgery(load_script):
    return load_script("surgery")


def test_compile_reads_the_declared_w16a16_profile(compiler, model_dir):
    parameters = compiler._component_parameters(load_model(model_dir), "w16a16")
    assert parameters == {"backbone": {"precision": "w16a16"}, "decoder": {"precision": "w16a16"}}


@pytest.mark.parametrize("case", ["unknown", "w8a8_backbone", "w8a8_decoder", "calibration", "order"])
def test_component_parameters_reject_other_profiles(compiler, model_dir, case):
    metadata = copy.deepcopy(load_model(model_dir))
    profile = metadata["build_profiles"][0]
    backbone, decoder = (binding["parameters"] for binding in profile["components"])
    if case == "unknown":
        profile["id"] = "w32a32"
    elif case == "w8a8_backbone":
        backbone["precision"] = "w8a8"
    elif case == "w8a8_decoder":
        decoder["precision"] = "w8a8"
    elif case == "calibration":
        backbone.update(calibration_bins=1024, calibration_samples=20)
    else:
        profile["components"].reverse()
    with pytest.raises(ValueError):
        compiler._component_parameters(metadata, "w16a16")


def test_bf16_components_quantize_without_calibration_data(compiler, monkeypatch):
    for name in ("QuantizationParams", "SkipCalibration", "bfloat16_scheme"):
        monkeypatch.setattr(compiler, name, MagicMock())
    loaded = MagicMock()
    monkeypatch.setattr(compiler, "load_model", lambda source: loaded)
    monkeypatch.setattr(compiler, "onnx_source", lambda *args, **kwargs: None)
    compiler.quantize_component("graph.onnx", "name", {"precision": "w16a16"})
    arguments = compiler.QuantizationParams.call_args.kwargs
    assert arguments["calibration_method"] is compiler.SkipCalibration.return_value
    assert loaded.quantize.call_args.kwargs["calibration_data"] is None
    with pytest.raises(ValueError, match="Unsupported precision"):
        compiler.quantization_config({"precision": "w8a8"})


def test_backbone_phase_saves_owned_evaluation_outputs(compiler, tmp_path, monkeypatch):
    image = np.zeros((1, 3, 640, 640), np.float32)
    tensors = [
        np.full((1, TOKENS, WIDTH), 2, np.float32),
        np.full((1, TOKENS, WIDTH), 3, np.float32),
        np.arange(TOKENS, dtype=np.float32)[None],
        np.full((1, TOKENS, 4), 4, np.float32),
    ]
    chosen = object()
    calls = []
    monkeypatch.setattr(compiler, "load_images", lambda *args: image)
    monkeypatch.setattr(compiler, "quantize_component", lambda *args: calls.append(args) or chosen)
    monkeypatch.setattr(compiler, "execute_backbone", lambda model, pixels: tensors)

    def compile_component(*args):
        # Simulate AFE recycling the execution storage after it has been saved.
        for tensor in tensors:
            tensor.fill(-99)

    monkeypatch.setattr(compiler, "compile_component", compile_component)
    parameters = {"precision": "w16a16"}
    compiler.backbone_phase("profile", parameters, tmp_path, ("eval",), tmp_path)
    assert calls[0][1:] == ("rt_detr_v2_r50vd_discrete_profile_backbone", parameters)
    with np.load(tmp_path / "backbone-evaluation.npz", allow_pickle=False) as values:
        assert np.all(values["attention_memory"] == 2)
        assert np.all(values["query_content"] == 3)
        assert np.all(values["proposal_scores"] == np.arange(TOKENS))
        assert np.all(values["reference_logits"] == 4)


def test_calibration_is_rgb_over_255_and_selection_is_disjoint(load_script, tmp_path):
    calibration = load_script("calibration")
    for i in range(8):
        Image.new("RGB", (4, 2), (255, 128, 0)).save(tmp_path / f"{i}.jpg")
    first = calibration.select_images(tmp_path, 42, 0, 3)
    next_ = calibration.select_images(tmp_path, 42, 3, 2)
    assert not set(first) & set(next_)
    assert first + next_ == calibration.select_images(tmp_path, 42, 0, 5)
    stream = io.BytesIO()
    Image.new("RGB", (4, 2), (255, 128, 0)).save(stream, format="PNG")
    pixels = calibration.preprocess_image(stream.getvalue())
    assert pixels.shape == (3, 640, 640) and pixels.dtype == np.float32
    np.testing.assert_array_equal(pixels[:, 0, 0], np.array([1, 128 / 255, 0], np.float32))
    assert calibration.MEAN.tolist() == [0.0, 0.0, 0.0] and calibration.STD.tolist() == [1.0, 1.0, 1.0]


def test_query_bridge_preserves_memory_and_stable_owned_rows(load_script):
    calibration = load_script("calibration")
    memory = np.ones((1, TOKENS, WIDTH), np.float32)
    content = np.arange(TOKENS * WIDTH, dtype=np.float32).reshape(1, TOKENS, WIDTH)
    scores = np.zeros((1, TOKENS), np.float32)
    refs = np.arange(TOKENS * 4, dtype=np.float32).reshape(1, TOKENS, 4)
    forwarded, selected, references = calibration.decoder_inputs([memory, content, scores, refs])
    assert forwarded is memory
    np.testing.assert_array_equal(selected, content[:, :300])
    np.testing.assert_array_equal(references, refs[:, :300])
    assert not np.shares_memory(selected, content) and not np.shares_memory(references, refs)


def reference_graph(layers=6):
    """Upstream's box refinement: each layer adds a delta to inverse_sigmoid(sigmoid(previous logits))."""
    h, n = onnx.helper, onnx.numpy_helper
    constants = [
        n.from_array(np.array(value, np.float32), name) for name, value in [("zero", 0), ("one", 1), ("eps", 1e-5)]
    ]

    def value(name):
        return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 300, 4])

    nodes, inputs, logits = [], [value("reference_logits")], "reference_logits"
    for layer in range(layers):
        p = f"layer{layer}/"
        inputs.append(value(p + "delta"))
        nodes += [
            h.make_node("Sigmoid", [logits], [p + "sigmoid"]),
            h.make_node("Clip", [p + "sigmoid", "zero", "one"], [p + "bounded"]),
            h.make_node("Sub", ["one", p + "bounded"], [p + "complement"]),
            h.make_node("Clip", [p + "bounded", "eps"], [p + "numerator"]),
            h.make_node("Clip", [p + "complement", "eps"], [p + "denominator"]),
            h.make_node("Div", [p + "numerator", p + "denominator"], [p + "ratio"]),
            h.make_node("Log", [p + "ratio"], [p + "inverse"]),
            h.make_node("Add", [p + "delta", p + "inverse"], [p + "refined"]),
        ]
        logits = p + "refined"
    nodes.append(h.make_node("Sigmoid", [logits], ["boxes"]))
    graph = h.make_graph(nodes, "reference_chain", inputs, [value("boxes")], constants)
    return h.make_model(graph, opset_imports=[h.make_opsetid("", OPSET)], ir_version=8)


def test_reference_rewrite_bounds_every_layer_and_keeps_the_tensor_contract(surgery):
    original = reference_graph()
    candidate = surgery.bounded_reference_logits(original)
    for field in ("input", "output"):
        assert [v.SerializeToString() for v in getattr(candidate.graph, field)] == [
            v.SerializeToString() for v in getattr(original.graph, field)
        ]
    assert not any(n.op_type in ("Log", "Div") for n in candidate.graph.node)
    clips = [n for n in candidate.graph.node if n.name.startswith("bounded_reference_logits_")]
    assert [n.input[0] for n in clips] == ["reference_logits"] + [f"layer{i}/refined" for i in range(5)]
    assert any(n.op_type == "Log" for n in original.graph.node), "caller graph was mutated"


@pytest.mark.parametrize("case", ["layers", "epsilon", "complement", "unrelated", "extra_log"])
def test_reference_rewrite_rejects_other_log_semantics(surgery, case):
    graph = reference_graph(layers=5 if case == "layers" else 6)
    nodes = {n.output[0]: n for n in graph.graph.node}
    if case == "epsilon":
        graph.graph.initializer[2].CopyFrom(onnx.numpy_helper.from_array(np.array(1e-4, np.float32), "eps"))
    elif case == "complement":
        nodes["layer2/complement"].input[0] = "zero"
    elif case == "unrelated":
        nodes["layer0/sigmoid"].input[0] = "layer0/delta"
    elif case == "extra_log":
        graph.graph.node.append(onnx.helper.make_node("Log", ["layer0/ratio"], ["unrelated_log"]))
    with pytest.raises(ValueError, match="Unsupported RT-DETRv2 graph"):
        surgery.bounded_reference_logits(graph)


def test_reference_rewrite_handles_saturation_but_is_not_claimed_bitwise_equal(surgery):
    ort = pytest.importorskip("onnxruntime")
    original = reference_graph()
    candidate = surgery.bounded_reference_logits(original)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    sessions = [
        ort.InferenceSession(m.SerializeToString(), options, providers=["CPUExecutionProvider"])
        for m in (original, candidate)
    ]
    rng = np.random.default_rng(3)
    feed = {v.name: rng.normal(0, 0.5, (1, 300, 4)).astype(np.float32) for v in original.graph.input}
    feed["reference_logits"] = np.resize(np.array([-30, -11.25, 0, 1, 11.2525, 3e38], np.float32), 1200).reshape(
        1, 300, 4
    )
    before, after = [s.run(None, feed)[0] for s in sessions]
    assert np.isfinite(after).all() and not np.array_equal(before, after)
    assert np.max(np.abs(before - after)) < 1e-3


def anchor_graph(anchors):
    """The backbone tail: reference logits are a content-dependent delta plus constant anchors."""
    h = onnx.helper
    graph = h.make_graph(
        [
            h.make_node("Relu", ["input"], ["delta"], name="delta"),
            h.make_node("Add", ["delta", "anchors"], ["reference_logits"], name="add"),
        ],
        "anchors",
        [h.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, TOKENS, 4])],
        [h.make_tensor_value_info("reference_logits", onnx.TensorProto.FLOAT, [1, TOKENS, 4])],
        [onnx.numpy_helper.from_array(anchors, "anchors")],
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", OPSET)], ir_version=8)


def test_finite_anchors_keep_valid_anchors_and_replace_only_invalid_ones(surgery):
    anchors = np.linspace(-4, 4, TOKENS * 4, dtype=np.float32).reshape(1, TOKENS, 4)
    anchors[0, :316] = np.finfo(np.float32).max
    rewritten = surgery.finite_invalid_anchors(anchor_graph(anchors))
    (value,) = [onnx.numpy_helper.to_array(i) for i in rewritten.graph.initializer]
    np.testing.assert_array_equal(value[0, 316:], anchors[0, 316:])
    assert np.all(value[0, :316] == surgery.INVALID_ANCHOR_LOGIT)


@pytest.mark.parametrize("case", ["no_invalid", "partial_row", "infinite"])
def test_finite_anchors_reject_other_anchor_tables(surgery, case):
    anchors = np.zeros((1, TOKENS, 4), np.float32)
    if case == "partial_row":
        anchors[0, 0, 0] = np.finfo(np.float32).max
    elif case == "infinite":
        anchors[0, 0] = np.finfo(np.float32).max
        anchors[0, 1, 0] = np.inf
    with pytest.raises(ValueError, match="unexpected anchor logits"):
        surgery.finite_invalid_anchors(anchor_graph(anchors))


def attention_graph(surgery, layers=None):
    """One upstream-style deformable-attention sampling per decoder layer, heads folded into the GridSample batch."""
    h, n = onnx.helper, onnx.numpy_helper
    heads, channels, queries, levels, points = (
        surgery.HEADS,
        surgery.HEAD_CHANNELS,
        surgery.QUERY_COUNT,
        surgery.LEVELS,
        surgery.POINTS,
    )
    tokens, total = surgery.TOKENS, sum(points)
    inputs, outputs, nodes, initializers = [], [], [], []
    for layer in range(surgery.DECODER_LAYERS if layers is None else layers):
        p = f"layer{layer}/"
        inputs += [
            h.make_tensor_value_info(p + "value", onnx.TensorProto.FLOAT, [1, tokens, heads, channels]),
            h.make_tensor_value_info(p + "grid", onnx.TensorProto.FLOAT, [1, queries, heads, total, 2]),
            h.make_tensor_value_info(p + "weights", onnx.TensorProto.FLOAT, [1, queries, heads, total]),
        ]
        outputs.append(h.make_tensor_value_info(p + "output", onnx.TensorProto.FLOAT, [1, queries, heads * channels]))
        initializers += [
            n.from_array(np.array([heads, channels, tokens], np.int64), p + "flat_shape"),
            n.from_array(np.array([heads, queries, total, 2], np.int64), p + "grid_shape"),
            n.from_array(np.array(points, np.int64), p + "points"),
            n.from_array(np.array([heads, 1, queries, total], np.int64), p + "weight_shape"),
            n.from_array(np.array([-1], np.int64), p + "last"),
            n.from_array(np.array([1, heads * channels, queries], np.int64), p + "merged_shape"),
        ]
        nodes += [
            h.make_node("Transpose", [p + "value"], [p + "value_t"], name=p + "value_t", perm=[0, 2, 3, 1]),
            h.make_node("Reshape", [p + "value_t", p + "flat_shape"], [p + "flat"], name=p + "flat"),
            h.make_node("Transpose", [p + "grid"], [p + "grid_t"], name=p + "grid_t", perm=[0, 2, 1, 3, 4]),
            h.make_node("Reshape", [p + "grid_t", p + "grid_shape"], [p + "grids"], name=p + "grids"),
            h.make_node(
                "Split",
                [p + "grids", p + "points"],
                [p + f"grid{i}" for i in range(len(levels))],
                name=p + "split",
                axis=-2,
            ),
            h.make_node("Transpose", [p + "weights"], [p + "weights_t"], name=p + "weights_t", perm=[0, 2, 1, 3]),
            h.make_node("Reshape", [p + "weights_t", p + "weight_shape"], [p + "weight"], name=p + "weight"),
        ]
        begin = 0
        for level, (height, width) in enumerate(levels):
            q = p + f"level{level}/"
            initializers += [
                n.from_array(np.array([begin], np.int64), q + "start"),
                n.from_array(np.array([begin + height * width], np.int64), q + "end"),
                n.from_array(np.array([2], np.int64), q + "axis"),
                n.from_array(np.array([heads, channels, height, width], np.int64), q + "map_shape"),
            ]
            nodes += [
                h.make_node(
                    "Slice", [p + "flat", q + "start", q + "end", q + "axis"], [q + "tokens"], name=q + "tokens"
                ),
                h.make_node("Reshape", [q + "tokens", q + "map_shape"], [q + "map"], name=q + "map"),
                h.make_node(
                    "GridSample",
                    [q + "map", p + f"grid{level}"],
                    [q + "sampled"],
                    name=q + "sampled",
                    **surgery.SAMPLING,
                ),
            ]
            begin += height * width
        nodes += [
            h.make_node(
                "Concat",
                [p + f"level{i}/sampled" for i in range(len(levels))],
                [p + "sampled"],
                name=p + "sampled",
                axis=-1,
            ),
            h.make_node("Mul", [p + "sampled", p + "weight"], [p + "weighted"], name=p + "weighted"),
            h.make_node("ReduceSum", [p + "weighted", p + "last"], [p + "reduced"], name=p + "reduced", keepdims=0),
            h.make_node("Reshape", [p + "reduced", p + "merged_shape"], [p + "merged"], name=p + "merged"),
            h.make_node("Transpose", [p + "merged"], [p + "output"], name=p + "output", perm=[0, 2, 1]),
        ]
    model = h.make_model(
        h.make_graph(nodes, "attention", inputs, outputs, initializers),
        opset_imports=[h.make_opsetid("", OPSET)],
        ir_version=8,
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


def random_feed(model, seed):
    rng = np.random.default_rng(seed)
    feed = {}
    for value in model.graph.input:
        dims = [d.dim_value for d in value.type.tensor_type.shape.dim]
        feed[value.name] = (
            (2 * rng.random(dims, dtype=np.float32) - 1) if "grid" in value.name else rng.random(dims, dtype=np.float32)
        )
    return feed


def test_per_head_attention_samples_each_head_alone_without_changing_the_result(surgery):
    ort = pytest.importorskip("onnxruntime")
    original = attention_graph(surgery)
    rewritten = surgery.per_head_attention(original)
    samples = [node for node in rewritten.graph.node if node.op_type == "GridSample"]
    assert len(samples) == surgery.DECODER_LAYERS * surgery.HEADS * len(surgery.LEVELS)
    shapes = {tuple(d.dim_value for d in v.type.tensor_type.shape.dim) for v in rewritten.graph.value_info}
    assert not any(dims and dims[0] == surgery.HEADS for dims in shapes)
    assert len(original.graph.node) == len(attention_graph(surgery).graph.node), "caller graph was mutated"
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    sessions = [
        ort.InferenceSession(m.SerializeToString(), options, providers=["CPUExecutionProvider"])
        for m in (original, rewritten)
    ]
    feed = random_feed(original, 7)
    before, after = (session.run(None, feed) for session in sessions)
    for expected, actual in zip(before, after, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("case", ["layers", "points", "span", "interpolation", "weights"])
def test_per_head_attention_rejects_other_attention_layouts(surgery, case):
    if case == "layers":
        model = attention_graph(surgery, layers=2)
    else:
        model = attention_graph(surgery)
        node = {n.name: n for n in model.graph.node}
        init = {i.name: i for i in model.graph.initializer}
        if case == "points":
            init["layer0/points"].CopyFrom(onnx.numpy_helper.from_array(np.array([3, 5, 4], np.int64), "layer0/points"))
        elif case == "span":
            init["layer0/level1/start"].CopyFrom(
                onnx.numpy_helper.from_array(np.array([0], np.int64), "layer0/level1/start")
            )
            init["layer0/level1/end"].CopyFrom(
                onnx.numpy_helper.from_array(np.array([1600], np.int64), "layer0/level1/end")
            )
        elif case == "interpolation":
            (mode,) = [a for a in node["layer0/level0/sampled"].attribute if a.name == "mode"]
            mode.s = b"bilinear"
        else:
            node["layer0/weights_t"].attribute[0].ints[:] = [0, 1, 2, 3]
    with pytest.raises(ValueError, match="Unsupported RT-DETRv2 graph"):
        surgery.per_head_attention(model)


def discrete_graph(surgery, layers=None):
    """Upstream-style discrete sampling: round each location to a pixel, clamp it, and gather that pixel."""
    h, n = onnx.helper, onnx.numpy_helper
    heads, channels, queries, levels, points = (
        surgery.HEADS,
        surgery.HEAD_CHANNELS,
        surgery.QUERY_COUNT,
        surgery.LEVELS,
        surgery.POINTS,
    )
    tokens, total = surgery.TOKENS, sum(points)
    inputs, outputs, nodes, initializers = [], [], [], []

    def constant(name, value, dtype=np.int64):
        initializers.append(n.from_array(np.asarray(value, dtype), name))
        return name

    for layer in range(surgery.DECODER_LAYERS if layers is None else layers):
        p = f"layer{layer}/"
        inputs += [
            h.make_tensor_value_info(p + "value", onnx.TensorProto.FLOAT, [1, tokens, heads, channels]),
            h.make_tensor_value_info(p + "locations", onnx.TensorProto.FLOAT, [1, queries, heads, total, 2]),
        ]
        outputs.append(
            h.make_tensor_value_info(p + "sampled", onnx.TensorProto.FLOAT, [heads, channels, queries, total])
        )
        nodes += [
            h.make_node("Transpose", [p + "value"], [p + "value_t"], perm=[0, 2, 3, 1]),
            h.make_node(
                "Reshape", [p + "value_t", constant(p + "flat_shape", [heads, channels, tokens])], [p + "flat"]
            ),
            h.make_node("Transpose", [p + "locations"], [p + "grid_t"], perm=[0, 2, 1, 3, 4]),
            h.make_node(
                "Reshape", [p + "grid_t", constant(p + "grid_shape", [heads, queries, total, 2])], [p + "grids"]
            ),
            h.make_node(
                "Split",
                [p + "grids", constant(p + "points", points)],
                [p + f"grid{i}" for i in range(len(levels))],
                axis=-2,
            ),
        ]
        begin = 0
        for level, ((height, width), count) in enumerate(zip(levels, points, strict=True)):
            q = p + f"level{level}/"
            nodes += [
                h.make_node(
                    "Slice",
                    [
                        p + "flat",
                        constant(q + "start", [begin]),
                        constant(q + "end", [begin + height * width]),
                        constant(q + "axis", [2]),
                    ],
                    [q + "tokens"],
                ),
                h.make_node(
                    "Reshape", [q + "tokens", constant(q + "map_shape", [heads, channels, height, width])], [q + "map"]
                ),
                h.make_node("Transpose", [q + "map"], [q + "pixels_t"], perm=[0, 2, 3, 1]),
                h.make_node("Reshape", [q + "pixels_t", constant(q + "pixels_shape", [-1, channels])], [q + "pixels"]),
                h.make_node(
                    "Mul", [p + f"grid{level}", constant(q + "size", [width, height], np.float32)], [q + "scaled"]
                ),
                h.make_node("Add", [q + "scaled", constant(q + "half", 0.5, np.float32)], [q + "shifted"]),
                h.make_node("Cast", [q + "shifted"], [q + "coord"], to=onnx.TensorProto.INT64),
                h.make_node("Gather", [q + "coord", constant(q + "x_axis", 0)], [q + "x_raw"], axis=3),
                h.make_node("Gather", [q + "coord", constant(q + "y_axis", 1)], [q + "y_raw"], axis=3),
                h.make_node(
                    "Clip", [q + "x_raw", constant(q + "zero", 0), constant(q + "x_max", width - 1)], [q + "x"]
                ),
                h.make_node(
                    "Clip", [q + "y_raw", constant(q + "zero_y", 0), constant(q + "y_max", height - 1)], [q + "y"]
                ),
                h.make_node("Mul", [q + "y", constant(q + "width", width)], [q + "row"]),
                h.make_node("Add", [q + "row", q + "x"], [q + "pixel"]),
                h.make_node(
                    "Add",
                    [q + "pixel", constant(q + "head", np.arange(heads).reshape(heads, 1, 1) * height * width)],
                    [q + "index"],
                ),
                h.make_node("Gather", [q + "pixels", q + "index"], [q + "gathered"], axis=0),
                h.make_node("Transpose", [q + "gathered"], [q + "sampled"], perm=[0, 3, 1, 2]),
            ]
            begin += height * width
        nodes.append(
            h.make_node(
                "Concat",
                [p + f"level{i}/sampled" for i in range(len(levels))],
                [p + "sampled"],
                name=p + "concat",
                axis=-1,
            )
        )
    model = h.make_model(
        h.make_graph(nodes, "discrete", inputs, outputs, initializers),
        opset_imports=[h.make_opsetid("", OPSET)],
        ir_version=8,
    )
    for index, node in enumerate(model.graph.node):
        node.name = node.name or f"node{index}"
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


def test_nearest_sampling_picks_the_pixels_discrete_sampling_gathers(surgery):
    ort = pytest.importorskip("onnxruntime")
    original = discrete_graph(surgery)
    rewritten = surgery.nearest_sampling(original)
    samples = [node for node in rewritten.graph.node if node.op_type == "GridSample"]
    assert len(samples) == surgery.DECODER_LAYERS * len(surgery.LEVELS)
    assert not any(node.op_type == "Cast" for node in rewritten.graph.node)
    rng = np.random.default_rng(5)
    feed = {
        value.name: (
            rng.uniform(-0.2, 1.2, [d.dim_value for d in value.type.tensor_type.shape.dim])
            if "locations" in value.name
            else rng.standard_normal([d.dim_value for d in value.type.tensor_type.shape.dim])
        ).astype(np.float32)
        for value in original.graph.input
    }
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    before, after = (
        ort.InferenceSession(m.SerializeToString(), options, providers=["CPUExecutionProvider"]).run(None, feed)
        for m in (original, rewritten)
    )
    for expected, actual in zip(before, after, strict=True):
        assert np.mean(np.any(expected != actual, axis=1)) <= surgery.MAX_TIE_FRACTION


def test_nearest_sampling_rejects_a_graph_that_already_interpolates(surgery):
    with pytest.raises(ValueError, match="Unsupported RT-DETRv2 graph"):
        surgery.nearest_sampling(attention_graph(surgery))


def test_sdk_system_exit_cannot_look_like_a_successful_phase(compiler):
    def sdk_failure():
        raise SystemExit()

    with pytest.raises(RuntimeError, match="failed"):
        compiler.execute_phase(sdk_failure, {})


@pytest.mark.parametrize("invocation", ["w16a16", "other"])
def test_registry_compile_cli_requires_the_profile_invocation(compiler, monkeypatch, tmp_path, invocation):
    calls = []
    model = tmp_path / "model.onnx"
    model.touch()
    monkeypatch.setattr(compiler, "compile_model", lambda *args: calls.append(args))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compile.py",
            "--model",
            str(model),
            "--build-profile",
            "w16a16",
            "--compile-invocation",
            invocation,
            "--fidelity-dataset",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "compiled"),
        ],
    )
    if invocation == "other":
        with pytest.raises(SystemExit) as error:
            compiler.main()
        assert error.value.code == 2
        assert calls == []
    else:
        assert compiler.main() == 0
        assert calls == [(model, invocation, tmp_path, tmp_path / "compiled")]


def test_compiled_packages_have_native_placement_and_real_checksums(compiler, model_dir, compiled, build_profile):
    from model_registry.fetch import sha256_file

    receipt = json.loads((compiled / "compile-outputs.json").read_text())
    assert receipt["model_id"] == "rt_detr_v2_r50vd_discrete" and receipt["build_profile_id"] == build_profile
    assert build_profile in {profile["id"] for profile in load_model(model_dir)["build_profiles"]}
    assert [item["component_id"] for item in receipt["outputs"]] == ["backbone", "decoder"]
    for item in receipt["outputs"]:
        path = compiled / item["mpk_path"]
        assert sha256_file(path)[0] == item["mpk_sha256"]
        compiler.audit_mpk(path, item["component_id"])
    fidelity = json.loads((compiled / "fidelity.json").read_text())
    assert fidelity["samples"] == 5 and fidelity["selection"]["offset"] >= 50
    assert [m["name"] for m in fidelity["metrics"]] == ["pred_boxes", "pred_logits"]
    assert len(receipt["derived_graphs"]) == 2
