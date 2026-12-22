"""Precision-profile, graph-rewrite and installed artifact contracts for RT-DETRv2 R50vd."""

from __future__ import annotations

import io
import json
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model
from model_utils.compile import component_parameters
from PIL import Image

OPSET = onnx_opset_version()
TOKENS, WIDTH = 8400, 256


@pytest.fixture
def compiler(load_script):
    return load_script("compile")


@pytest.fixture
def surgery(load_script):
    return load_script("surgery")


@pytest.fixture
def quantize(load_script):
    return load_script("quantize")


def afe_defines(monkeypatch):
    """Stand in for the compiler's quantization definitions, which quantization_config imports when called."""
    defines = SimpleNamespace(QuantizationParams=MagicMock(), SkipCalibration=MagicMock(), bfloat16_scheme=MagicMock())
    monkeypatch.setitem(sys.modules, "afe.apis.defines", defines)
    return defines


@pytest.mark.parametrize("component", ["backbone", "decoder"])
def test_each_declared_component_quantizes_bf16_without_calibration(quantize, model_dir, monkeypatch, component):
    defines = afe_defines(monkeypatch)

    quantize.quantization_config(component_parameters(model_dir, "w16a16", component))

    arguments = defines.QuantizationParams.call_args.kwargs
    assert arguments["calibration_method"] is defines.SkipCalibration.return_value
    assert arguments["activation_quantization_scheme"] is defines.bfloat16_scheme.return_value
    assert arguments["weight_quantization_scheme"] is defines.bfloat16_scheme.return_value


@pytest.mark.parametrize(
    "parameters",
    [{"precision": "w8a8"}, {"precision": "w16a16", "calibration_samples": 20}, {"precision": "w16a16", "x": 1}],
)
def test_quantization_config_rejects_undeclared_settings(quantize, monkeypatch, parameters):
    afe_defines(monkeypatch)
    with pytest.raises(ValueError, match="unsupported build parameters"):
        quantize.quantization_config(parameters)


def test_bf16_components_quantize_without_calibration_data(compiler, monkeypatch):
    quantized, calls = object(), []

    def quantize(**kwargs):
        calls.append(kwargs)
        return quantized

    monkeypatch.setattr(compiler, "load_model", lambda source: SimpleNamespace(quantize=quantize))
    monkeypatch.setattr(compiler, "onnx_source", lambda *args, **kwargs: None)
    monkeypatch.setattr(compiler, "quantization_config", lambda parameters: "config")

    assert compiler.quantize_component("graph.onnx", "name", {"precision": "w16a16"}) is quantized
    assert calls[0]["calibration_data"] is None and calls[0]["quantization_config"] == "config"


def test_compile_backbone_saves_owned_evaluation_outputs(compiler, tmp_path, monkeypatch):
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

    def execute(model, pixels):
        assert model is chosen
        return tensors

    def compile_component(*args):
        # Simulate AFE recycling the execution storage after it has been saved.
        for tensor in tensors:
            tensor.fill(-99)

    monkeypatch.setattr(compiler, "execute_backbone", execute)
    monkeypatch.setattr(compiler, "compile_component", compile_component)
    parameters = {"precision": "w16a16"}
    graph = tmp_path / "backbone.onnx"

    compiler.compile_backbone(graph, "profile", parameters, tmp_path, ("eval",), tmp_path)

    assert calls == [(graph, "rt_detr_v2_r50vd_profile_backbone", parameters)]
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
    # A mixed COCO root's val2017 images are scored, so they never measure fidelity; cal2017/ images in nested shards
    # still do.
    mixed = tmp_path / "coco"
    for split in ("cal2017", "cal2017/shard_1", "val2017"):
        (mixed / split).mkdir(parents=True)
        for i in range(4):
            Image.new("RGB", (4, 2), (255, 128, 0)).save(mixed / split / f"{i}.jpg")
    selected = calibration.select_images(mixed, 42, 0, 8)
    assert sorted(name.rsplit("/", 1)[0] for name in selected) == ["cal2017"] * 4 + ["cal2017/shard_1"] * 4
    # A validation-only source has no cal2017/, so its nested val2017 images measure fidelity.
    validation = tmp_path / "validation"
    shutil.copytree(mixed / "val2017", validation / "val2017")
    assert {name.split("/")[0] for name in calibration.select_images(validation, 42, 0, 4)} == {"val2017"}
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


def test_interface_constants_agree_across_scripts(load_script):
    calibration, surgery = load_script("calibration"), load_script("surgery")
    detector = load_script("inference").RtDetrV2R50vd
    assert (calibration.TOKENS, calibration.WIDTH) == surgery.DECODER_INPUTS["attention_memory"][1:]
    assert (detector.PROPOSALS, detector.QUERY_WIDTH) == surgery.DECODER_INPUTS["attention_memory"][1:]
    assert calibration.QUERY_COUNT == detector.QUERY_COUNT == surgery.QUERY_COUNT
    assert calibration.IMAGE_SIZE == surgery.IMAGE_SIZE and detector.CLASSES == surgery.CLASSES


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


def attention_graph(graph, layers):
    """Upstream-style deformable-attention samplings, one per layer, with the heads folded into the GridSample batch."""
    h, n = onnx.helper, onnx.numpy_helper
    heads, channels, queries, levels, points = (
        graph.HEADS,
        graph.HEAD_CHANNELS,
        graph.QUERY_COUNT,
        graph.LEVELS,
        graph.POINTS,
    )
    tokens, total = graph.TOKENS, sum(points)
    inputs, outputs, nodes, initializers = [], [], [], []
    for layer in range(layers):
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
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=0,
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


def test_per_head_attention_samples_each_head_alone_without_changing_the_result(surgery, load_script):
    ort = pytest.importorskip("onnxruntime")
    graph = load_script("utils.surgery_helpers")
    original = attention_graph(graph, surgery.DECODER_LAYERS)
    original_size = len(original.graph.node)
    rewritten = surgery.per_head_attention(original)
    samples = [node for node in rewritten.graph.node if node.op_type == "GridSample"]
    assert len(samples) == surgery.DECODER_LAYERS * graph.HEADS * len(graph.LEVELS)
    shapes = {tuple(d.dim_value for d in v.type.tensor_type.shape.dim) for v in rewritten.graph.value_info}
    assert not any(dims and dims[0] == graph.HEADS for dims in shapes)
    assert len(original.graph.node) == original_size, "caller graph was mutated"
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
def test_per_head_attention_rejects_other_attention_layouts(surgery, load_script, case):
    graph = load_script("utils.surgery_helpers")
    if case == "layers":
        model = attention_graph(graph, layers=2)
    else:
        model = attention_graph(graph, surgery.DECODER_LAYERS)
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
            mode.s = b"nearest"
        else:
            node["layer0/weights_t"].attribute[0].ints[:] = [0, 1, 2, 3]
    with pytest.raises(ValueError, match="Unsupported RT-DETRv2 graph"):
        surgery.per_head_attention(model)


def test_sdk_system_exit_cannot_look_like_a_successful_worker():
    from model_utils.compile import _run_subprocess_worker

    def sdk_failure():
        raise SystemExit()

    with pytest.raises(RuntimeError, match="failed"):
        _run_subprocess_worker(sdk_failure, {})


@pytest.mark.parametrize("invocation", ["w16a16", "other"])
def test_registry_compile_cli_requires_the_profile_invocation(compiler, monkeypatch, tmp_path, invocation):
    calls = []
    backbone, decoder = tmp_path / "backbone.onnx", tmp_path / "decoder.onnx"
    backbone.touch()
    decoder.touch()
    monkeypatch.setattr(compiler, "compile_model", lambda *args: calls.append(args) or {})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compile.py",
            "--model",
            str(backbone),
            "--model",
            str(decoder),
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
        assert calls == [(backbone, decoder, invocation, tmp_path, tmp_path / "compiled")]


def test_compiled_packages_have_native_placement_and_real_checksums(compiler, model_dir, compiled, build_profile):
    from model_registry.fetch import sha256_file

    receipt = json.loads((compiled / "compile-outputs.json").read_text())
    assert receipt["model_id"] == "rt_detr_v2_r50vd" and receipt["build_profile_id"] == build_profile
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


def write_mpk(path, manifest, names=("model.elf",)):
    """Write an MPK archive holding manifest and empty files named names."""
    import tarfile

    with tarfile.open(path, "w:gz") as archive:
        members = {"model_mpk.json": json.dumps(manifest).encode(), **{name: b"" for name in names}}
        for name, content in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


def package_manifest(surgery, component):
    """A manifest with one MLA partition and a pass-through EV74 adapter that meets the component's contract."""
    inputs = {"input": surgery.INPUT_SHAPE} if component == "backbone" else surgery.DECODER_INPUTS
    shapes = surgery.BACKBONE_OUTPUTS if component == "backbone" else surgery.OUTPUTS
    sizes = {name: int(np.prod(shape)) * 4 for name, shape in inputs.items()}
    outputs = [{"size": int(np.prod(shape)) * 4} for shape in shapes.values()]
    return {
        "input_nodes": [{"name": name, "size": size} for name, size in sizes.items()],
        "plugins": [
            {"sequence": 2, "processor": "EV74", "config_params": {"kernel": "pass_through"}, "output_nodes": outputs},
            {"sequence": 1, "processor": "MLA"},
        ],
    }


@pytest.mark.parametrize("component", ["backbone", "decoder"])
def test_audit_accepts_the_component_contract(compiler, surgery, tmp_path, component):
    manifest = package_manifest(surgery, component)
    assert compiler.audit_mpk(write_mpk(tmp_path / "a_mpk.tar.gz", manifest), component) == manifest


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("versioned_library", "without host model fallback"),
        ("two_mla", "without host model fallback"),
        ("cpu", "without host model fallback"),
        ("input", "public input/output contract"),
        ("outputs", "public input/output contract"),
        ("kernel", "public input/output contract"),
    ],
)
def test_audit_rejects_fallback_and_contract_drift(compiler, surgery, tmp_path, case, message):
    manifest, names = package_manifest(surgery, "decoder"), ["model.elf"]
    if case == "versioned_library":
        names.append("lib/fallback.so.1")
    elif case == "two_mla":
        manifest["plugins"].append({"sequence": 0, "processor": "MLA"})
    elif case == "cpu":
        manifest["plugins"].append({"sequence": 3, "processor": "CPU"})
    elif case == "input":
        manifest["input_nodes"][0]["size"] += 4
    elif case == "outputs":
        outputs = manifest["plugins"][0]["output_nodes"]
        outputs[0], outputs[1] = outputs[1], outputs[0]
    else:
        manifest["plugins"][0]["config_params"]["kernel"] = "detessellate"
    with pytest.raises(ValueError, match=message):
        compiler.audit_mpk(write_mpk(tmp_path / "a_mpk.tar.gz", manifest, names), "decoder")
