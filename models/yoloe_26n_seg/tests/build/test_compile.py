"""Checks of the surgery's rewrites on small graphs, the quantization and calibration recipe, the compile outputs, and
the compiled MPKs.

Adapted from models/yolo_world_s/tests/build/test_compile.py. The rewrites on the real graphs are checked against
Ultralytics in test_conversion.py, where Ultralytics is installed.
"""

import hashlib
import importlib
import io
import json
import sys
import tarfile
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

OPSET = onnx_opset_version()
FLOAT = onnx.TensorProto.FLOAT
MIXED, BF16 = "w16a16_w8a8_mixed", "w16a16"
W8A8, W8A16 = "w16a16_w8a8", "w16a16_w8a16"
ENCODERS = ("text_encoder", "visual_prompt_encoder")


def _source_detector(surgery, seed=0):
    """A detector shaped like the exported one at its heads: per level a box conv, a class embedding conv and a mask
    coefficient conv on the pooled image, BNContrastiveHead's contrast with the normalized text embeddings, scale and
    bias, the prototypes' last conv and SiLU, then a stand-in for upstream's decode. Pools and 1x1 convs stand in for
    the network; only names, shapes and wiring matter."""
    rng = np.random.default_rng(seed)
    nodes, initializers, decoded = [], [], []

    def constant(name, value):
        initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    # BNContrastiveHead's F.normalize: an empty slot's zero embedding stays zero because the norm is clipped.
    text = "/model.23/cv4.0/Div_output_0"
    nodes += [
        helper.make_node("ReduceL2", ["text_embeddings"], ["/text_norm"], axes=[-1], keepdims=1, name="/text/ReduceL2"),
        helper.make_node("Clip", ["/text_norm", constant("eps", np.float32(1e-12))], ["/text_clip"], name="/text/Clip"),
        helper.make_node("Div", ["text_embeddings", "/text_clip"], [text], name="/model.23/cv4.0/Div"),
    ]
    for level, (stride, grid) in enumerate(zip(surgery.STRIDES, surgery.GRIDS, strict=True)):
        pooled, prefix = f"/pooled_{level}", "/model.23"
        nodes.append(
            helper.make_node("AveragePool", ["images"], [pooled], kernel_shape=[stride] * 2, strides=[stride] * 2)
        )
        box = surgery.BOX_HEADS[f"bbox_{level}"]
        nodes.append(
            helper.make_node(
                "Conv",
                [pooled, constant(f"box_w{level}", rng.normal(size=(4, 3, 1, 1)).astype(np.float32))],
                [box],
                name=f"{prefix}/cv2.{level}/cv2.{level}.2/Conv",
            )
        )
        embedding = surgery.CLASS_EMBEDDINGS[level]
        nodes.append(
            helper.make_node(
                "Conv",
                [pooled, constant(f"class_w{level}", rng.normal(size=(512, 3, 1, 1)).astype(np.float32))],
                [embedding],
                name=f"{prefix}/cv3.{level}/cv3.{level}.2/Conv",
            )
        )
        head = f"{prefix}/cv4.{level}"
        nodes += [
            helper.make_node(
                "Reshape", [embedding, constant(f"flat{level}", [1, 512, -1])], [f"{head}/flat"], name=f"{head}/Reshape"
            ),
            helper.make_node("MatMul", [text, f"{head}/flat"], [f"{head}/scores"], name=f"{head}/MatMul"),
            helper.make_node(
                "Reshape",
                [f"{head}/scores", constant(f"grid{level}", [1, 80, grid, grid])],
                [f"{head}/map"],
                name=f"{head}/Reshape_1",
            ),
            helper.make_node(
                "Mul",
                [f"{head}/map", constant(f"scale{level}", np.float32(2.5))],
                [f"{head}/scaled"],
                name=f"{head}/Mul",
            ),
            helper.make_node(
                "Add",
                [f"{head}/scaled", constant(f"bias{level}", np.float32(-10 - level))],
                [surgery.CLASS_HEADS[f"class_logit_{level}"]],
                name=f"{head}/Add",
            ),
        ]
        coefficients = surgery.MASK_HEADS[f"mask_coeff_{level}"]
        nodes.append(
            helper.make_node(
                "Conv",
                [pooled, constant(f"mask_w{level}", rng.normal(size=(32, 3, 1, 1)).astype(np.float32))],
                [coefficients],
                name=f"{prefix}/cv5.{level}/cv5.{level}.2/Conv",
            )
        )
        decoded += [
            helper.make_tensor_value_info(box, FLOAT, [1, 4, grid, grid]),
            helper.make_tensor_value_info(surgery.CLASS_HEADS[f"class_logit_{level}"], FLOAT, [1, 80, grid, grid]),
            helper.make_tensor_value_info(coefficients, FLOAT, [1, 32, grid, grid]),
        ]
    # Proto26's last convolution and its SiLU, at stride 4, which upstream exports as output1.
    proto = "/model.23/proto/cv3"
    nodes += [
        helper.make_node("AveragePool", ["images"], ["/pooled_proto"], kernel_shape=[4, 4], strides=[4, 4]),
        helper.make_node(
            "Conv",
            ["/pooled_proto", constant("proto_w", rng.normal(size=(32, 3, 1, 1)).astype(np.float32))],
            [f"{proto}/conv/Conv_output_0"],
            name=f"{proto}/conv/Conv",
        ),
        helper.make_node(
            "Sigmoid", [f"{proto}/conv/Conv_output_0"], [f"{proto}/act/Sigmoid_output_0"], name=f"{proto}/act/Sigmoid"
        ),
        helper.make_node(
            "Mul",
            [f"{proto}/conv/Conv_output_0", f"{proto}/act/Sigmoid_output_0"],
            [surgery.PROTO_HEAD],
            name=f"{proto}/act/Mul",
        ),
    ]
    # A stand-in for upstream's decode, which the cut removes.
    nodes.append(helper.make_node("Identity", [decoded[0].name], ["output0"], name="/decode"))
    decoded += [
        helper.make_tensor_value_info("output0", FLOAT, [1, 4, 80, 80]),
        helper.make_tensor_value_info(surgery.PROTO_HEAD, FLOAT, [1, 32, 160, 160]),
    ]
    inputs = [
        helper.make_tensor_value_info(name, FLOAT, shape) for name, shape in surgery.SOURCE_DETECTOR_INPUTS.items()
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "detector", inputs, decoded, initializers),
        opset_imports=[helper.make_opsetid("", OPSET)],
        ir_version=10,
    )
    onnx.checker.check_model(model)
    return model


def _source_visual(surgery, seed=2):
    """A visual prompt encoder shaped like the exported get_visual_pe at SAVPE: the prompt features cv4 and the
    embedding features cv3 on the pooled image, the reshape chains of upstream's batch of prompts, the mask
    convolution cv5, cv6's attention maps, then a stand-in for upstream's pooling ending in its normalization."""
    rng = np.random.default_rng(seed)
    nodes, initializers = [], []

    def constant(name, value):
        initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def conv(name, inputs, out_channels, in_channels, kernel=1):
        weight = rng.normal(size=(out_channels, in_channels, kernel, kernel)).astype(np.float32) / in_channels
        nodes.append(
            helper.make_node(
                "Conv",
                [
                    inputs,
                    constant(f"{name}.weight", weight),
                    constant(f"{name}.bias", np.zeros(out_channels, np.float32)),
                ],
                [f"{name}_output_0"],
                name=name,
                pads=[kernel // 2] * 4,
            )
        )
        return f"{name}_output_0"

    groups, grid = surgery.SAVPE_GROUPS, surgery.MASK_GRID
    nodes.append(helper.make_node("AveragePool", ["images"], ["/pooled"], kernel_shape=[8, 8], strides=[8, 8]))
    prompt = conv("/savpe/cv4/Conv", "/pooled", groups, 3)
    features = conv("/savpe/cv3/Conv", "/pooled", surgery.EMBEDDING, 3)
    nodes += [
        helper.make_node(
            "Reshape", [prompt, constant("q5", [1, 1, groups, grid, grid])], ["/q1"], name="/savpe/Reshape_1"
        ),
        helper.make_node("Expand", ["/q1", constant("q5e", [1, 1, groups, grid, grid])], ["/q2"], name="/savpe/Expand"),
        helper.make_node("Reshape", ["/q2", constant("q4", [1, groups, grid, grid])], ["/q3"], name="/savpe/Reshape_2"),
        helper.make_node(
            "Reshape", ["region_mask", constant("m5", [1, 1, 1, grid, grid])], ["/m1"], name="/savpe/Reshape_3"
        ),
        helper.make_node("Reshape", ["/m1", constant("m4", [1, 1, grid, grid])], ["/m2"], name="/savpe/Reshape_4"),
    ]
    masked = conv("/savpe/cv5/Conv", "/m2", groups, 1, kernel=3)
    nodes.append(
        helper.make_node("Concat", ["/q3", masked], ["/savpe/Concat_2_output_0"], name="/savpe/Concat_2", axis=1)
    )
    hidden = conv("/savpe/cv6/cv6.0/conv/Conv", "/savpe/Concat_2_output_0", groups, 2 * groups, kernel=3)
    attention = conv("/savpe/cv6/cv6.1/Conv", hidden, groups, groups, kernel=3)
    assert attention == surgery.SAVPE_ATTENTION and features == surgery.SAVPE_FEATURES
    # A stand-in for upstream's masked softmax pooling of the one prompt, which the rewrite replaces; only its
    # normalization is read.
    nodes += [
        helper.make_node("ReduceMean", [features], ["/mean"], axes=[2, 3], keepdims=0),
        helper.make_node("ReduceMean", [attention], ["/attention_mean"], axes=[1, 2, 3], keepdims=0),
        helper.make_node("Add", ["/mean", "/attention_mean"], ["/sum"]),
        helper.make_node("Reshape", ["/sum", constant("prompts", [1, 1, surgery.EMBEDDING])], ["/pooled_features"]),
        helper.make_node("ReduceL2", ["/pooled_features"], ["/norm"], axes=[-1], keepdims=1, name="/savpe/ReduceL2"),
        helper.make_node("Clip", ["/norm", constant("eps", np.float32(1e-12)), ""], ["/clip"], name="/savpe/Clip"),
        helper.make_node("Div", ["/pooled_features", "/clip"], ["class_embedding"], name="/savpe/Div"),
    ]
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "visual_prompt_encoder",
            [helper.make_tensor_value_info(n, FLOAT, shape) for n, shape in surgery.SOURCE_VISUAL_INPUTS.items()],
            [helper.make_tensor_value_info(n, FLOAT, shape) for n, shape in surgery.SOURCE_VISUAL_OUTPUTS.items()],
            initializers,
        ),
        opset_imports=[helper.make_opsetid("", OPSET)],
        ir_version=10,
    )
    onnx.checker.check_model(model)
    return model


def _savpe(attention, features, mask, groups):
    """Upstream SAVPE's pooling in NumPy: per group, a softmax over the region's cells of the group's attention map
    weights the group's features; the pooled embedding is L2-normalized."""
    cells = mask.reshape(-1) > 0
    scores = attention.reshape(groups, -1)[:, cells]
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    grouped = features.reshape(groups, features.shape[1] // groups, -1)[:, :, cells]
    pooled = np.einsum("gn,gcn->gc", weights, grouped).reshape(-1)
    return pooled / np.linalg.norm(pooled)


@pytest.fixture
def surgery(load_script):
    return load_script("surgery")


@pytest.fixture
def prepared_detector(surgery):
    return surgery.masked_raw_heads(_source_detector(surgery))


def _feed(surgery, slots_used, seed=1):
    rng = np.random.default_rng(seed)
    embeddings = np.zeros(surgery.DETECTOR_INPUTS["text_embeddings"], np.float32)
    embeddings[0, :slots_used] = rng.normal(size=(slots_used, 512))
    mask = np.zeros(surgery.DETECTOR_INPUTS["prompt_mask"], np.float32)
    mask[0, :slots_used] = 1
    return {
        "images": rng.random(surgery.DETECTOR_INPUTS["images"], dtype=np.float32),
        "text_embeddings": embeddings,
    }, mask


def test_cut_keeps_the_heads_and_masks_every_unused_slot(surgery, prepared_detector):
    source = _source_detector(surgery)
    inputs, mask = _feed(surgery, slots_used=3)
    names = [value.name for value in source.graph.output]
    expected = dict(zip(names, ReferenceEvaluator(source).run(None, inputs), strict=True))

    outputs = ReferenceEvaluator(prepared_detector).run(None, {**inputs, "prompt_mask": mask})

    assert [value.name for value in prepared_detector.graph.input] == list(surgery.DETECTOR_INPUTS)
    assert [value.name for value in prepared_detector.graph.output] == list(surgery.DETECTOR_OUTPUTS)
    actual = dict(zip(surgery.DETECTOR_OUTPUTS, outputs, strict=True))
    for name, head in surgery.BOX_HEADS.items():
        np.testing.assert_array_equal(actual[name], expected[head])
    for name, head in surgery.CLASS_HEADS.items():
        assert list(actual[name].shape) == surgery.DETECTOR_OUTPUTS[name]
        np.testing.assert_allclose(actual[name][:, :3], expected[head][:, :3], rtol=0, atol=1e-5)
        # A masked slot's logit is exact and far below anything a sigmoid can tell from 0, whatever its bias.
        assert np.all(actual[name][:, 3:] == surgery.MASKED_LOGIT) and surgery.MASKED_LOGIT <= -1e4
    # The mask coefficients and prototypes pass through unchanged, whatever the prompt mask holds.
    for name, head in surgery.MASK_HEADS.items():
        np.testing.assert_array_equal(actual[name], expected[head])
    np.testing.assert_array_equal(actual["mask_proto"], expected[surgery.PROTO_HEAD])
    # Upstream's decode is gone.
    assert "/decode" not in {node.name for node in prepared_detector.graph.node}


def test_visual_prompt_encoder_pools_each_group_over_the_region_only(surgery):
    """The 4-D rewrite computes SAVPE's masked softmax pooling with finite scores outside the region: cells there
    get no weight, however their attention scores."""
    source = _source_visual(surgery)
    rng = np.random.default_rng(3)
    images = rng.random(surgery.SOURCE_VISUAL_INPUTS["images"], dtype=np.float32)
    mask = np.zeros(surgery.SOURCE_VISUAL_INPUTS["region_mask"], np.float32)
    mask[0, 0, 30:41, 12:17] = 1
    probe = onnx.ModelProto()
    probe.CopyFrom(source)
    del probe.graph.output[:]
    probe.graph.output.extend(
        helper.make_tensor_value_info(name, FLOAT, None) for name in (surgery.SAVPE_ATTENTION, surgery.SAVPE_FEATURES)
    )
    attention, features = ReferenceEvaluator(probe).run(None, {"images": images, "region_mask": mask})

    prepared = surgery.four_d_visual_prompt_encoder(source)
    (embedding,) = ReferenceEvaluator(prepared).run(None, {"images": images, "region_mask": mask})

    assert [value.name for value in prepared.graph.input] == list(surgery.VISUAL_INPUTS)
    assert [value.name for value in prepared.graph.output] == list(surgery.VISUAL_OUTPUTS)
    assert list(embedding.shape) == surgery.VISUAL_OUTPUTS["class_embedding"]
    expected = _savpe(attention, features, mask, surgery.SAVPE_GROUPS)
    np.testing.assert_allclose(embedding.reshape(-1), expected, rtol=0, atol=1e-5)
    # The rewrite reads the mask and the prompt features directly: one prompt keeps the upstream reshapes' shapes.
    operations = {node.op_type for node in prepared.graph.node}
    assert not operations & {"Reshape", "Expand", "Not", "Cast", "MatMul"} and surgery.REGION_MASK > -1e5


def test_visual_prompt_encoder_rewrite_rejects_a_graph_without_savpe(surgery):
    model = _source_visual(surgery)
    for node in model.graph.node:
        node.output[:] = [value + "_renamed" if value == surgery.SAVPE_FEATURES else value for value in node.output]
        node.input[:] = [value + "_renamed" if value == surgery.SAVPE_FEATURES else value for value in node.input]

    with pytest.raises(ValueError, match="Unsupported YOLOE-26 graph"):
        surgery.four_d_visual_prompt_encoder(model)


def test_masked_logit_is_exact_in_bf16(surgery):
    value = np.array(surgery.MASKED_LOGIT, np.float32)
    assert (value.view(np.uint32) & 0xFFFF) == 0


@pytest.mark.parametrize(
    "head",
    [
        "/model.23/cv2.1/cv2.1.2/Conv_output_0",
        "/model.23/cv4.2/Add_output_0",
        "/model.23/cv5.0/cv5.0.2/Conv_output_0",
        "output1",
    ],
)
def test_cut_rejects_a_graph_without_a_head(surgery, head):
    model = _source_detector(surgery)
    for node in model.graph.node:
        node.output[:] = [value + "_renamed" if value == head else value for value in node.output]

    with pytest.raises(ValueError, match="Unsupported YOLOE-26 graph"):
        surgery.masked_raw_heads(model)


def test_token_lookup_places_each_token_and_selects_the_end_of_text(surgery):
    table = np.arange(49408 * 512, dtype=np.float32).reshape(49408, 512)
    ids = np.zeros(surgery.CONTEXT_TOKENS, np.int64)
    ids[:4] = [49406, 1125, 2533, 49407]

    inputs = surgery.token_lookup(ids, table)

    assert {name: list(value.shape) for name, value in inputs.items()} == surgery.TEXT_INPUTS
    np.testing.assert_array_equal(inputs["token_embeddings"][0, :, 0, 2], table[2533])
    np.testing.assert_array_equal(inputs["eos_selector"].reshape(-1), np.eye(surgery.CONTEXT_TOKENS)[3])
    with pytest.raises(ValueError, match="77 token IDs"):
        surgery.token_lookup(ids[:16], table)


def test_causal_mask_becomes_finite_and_rejects_another_mask(surgery):
    tokens = surgery.CONTEXT_TOKENS
    source = np.triu(np.full((tokens, tokens), -np.inf, np.float32), k=1)

    mask = surgery.causal_mask(source, "fixture")

    # [1, key, 1, query]: a query sees each key up to itself.
    assert mask.shape == (1, tokens, 1, tokens)
    assert mask[0, 2, 0, 5] == 0 and mask[0, 5, 0, 2] == surgery.CAUSAL_MASK
    with pytest.raises(ValueError, match="not causal"):
        surgery.causal_mask(source.T, "fixture")


def test_finite_clip_bounds_an_open_maximum(surgery):
    graph = helper.make_model(
        helper.make_graph(
            [helper.make_node("Clip", ["norm", "eps", ""], ["bounded"], name="norm_clip")],
            "normalization",
            [helper.make_tensor_value_info("norm", FLOAT, [1])],
            [helper.make_tensor_value_info("bounded", FLOAT, [1])],
            [numpy_helper.from_array(np.array(1e-12, np.float32), "eps")],
        ),
        opset_imports=[helper.make_opsetid("", OPSET)],
        ir_version=10,
    )
    surgery.finite_clip_bounds(graph)
    bound = numpy_helper.to_array(graph.graph.initializer[-1])
    assert np.isfinite(bound) and bound > 1e30
    assert graph.graph.node[0].input[2] == "norm_clip/finite_max"
    onnx.checker.check_model(graph)


@pytest.fixture
def afe_defines(load_script, monkeypatch):
    """Replace the AFE configuration builders with readable values, so a test sees what reaches quantize().

    It runs after load_script, which puts stand-ins for AFE in place where the Model Compiler is not installed."""
    defines = importlib.import_module("afe.apis.defines")
    monkeypatch.setattr(defines, "QuantizationParams", lambda **values: values)
    monkeypatch.setattr(defines, "BiasCorrectionType", SimpleNamespace(REGULAR="regular"))
    monkeypatch.setattr(defines, "HistogramMSEMethod", lambda num_bins: ("histogram_mse", num_bins))
    monkeypatch.setattr(defines, "SkipCalibration", lambda: "skip")
    monkeypatch.setattr(defines, "bfloat16_scheme", lambda: "bfloat16")
    monkeypatch.setattr(defines, "quantization_scheme", lambda **values: ("int", values))


BF16_CONFIG = {
    "activation_quantization_scheme": "bfloat16",
    "weight_quantization_scheme": "bfloat16",
    "calibration_method": "skip",
}
INT8_WEIGHTS = ("int", {"asymmetric": False, "per_channel": True, "bits": 8})
INT8_CONFIG = {
    "activation_quantization_scheme": ("int", {"asymmetric": True, "per_channel": False, "bits": 8}),
    "weight_quantization_scheme": INT8_WEIGHTS,
    "calibration_method": ("histogram_mse", 2048),
    "biascorr_type": "regular",
}
# Each profile's detector, at the precisions the YOLO26 siblings ship (models/yolo26n/scripts/quantize.py).
DETECTOR_CONFIGS = {
    BF16: BF16_CONFIG,
    MIXED: INT8_CONFIG,
    W8A8: INT8_CONFIG,
    W8A16: {
        "activation_quantization_scheme": "bfloat16",
        "weight_quantization_scheme": INT8_WEIGHTS,
        "calibration_method": "skip",
        "per_token_quant": True,
    },
}


@pytest.mark.parametrize("profile_id", list(DETECTOR_CONFIGS))
def test_each_component_of_each_profile_has_its_quantization(load_script, afe_defines, profile_id):
    """Profiles model.yaml does not declare skip."""
    from model_registry.errors import ValidationError

    quantize = load_script("quantize")
    try:
        text, visual, detector = [
            quantize.component_parameters(quantize.MODEL_DIR, profile_id, component)
            for component in ("text_encoder", "visual_prompt_encoder", "detector")
        ]
    except ValidationError:
        pytest.skip(f"model.yaml does not declare {profile_id}")

    # Both encoders are BF16 in every profile: INT8 activations destroy MobileCLIP2's text features, and an earlier INT8
    # visual prompt encoder (Model Compiler 3.0.0) gave cosine 0 to the float embedding, likely because the finite
    # score outside an example region sets its softmax's INT8 range.
    assert quantize.quantization_config(text) == quantize.quantization_config(visual) == BF16_CONFIG
    assert quantize.quantization_config(detector) == DETECTOR_CONFIGS[profile_id]
    # Only a detector with INT8 activations calibrates.
    assert ("calibration_samples" in detector) == (DETECTOR_CONFIGS[profile_id]["calibration_method"] != "skip")


def test_quantization_rejects_an_unknown_precision(load_script, afe_defines):
    with pytest.raises(ValueError, match="unsupported precision: w4a8"):
        load_script("quantize").quantization_config({"precision": "w4a8"})


def test_bf16_nodes_find_each_role_at_every_level(load_script, prepared_detector):
    quantize = load_script("quantize")

    boxes = quantize.bf16_nodes(prepared_detector, ("box_conv",))
    classes = quantize.bf16_nodes(prepared_detector, ("class_conv",))
    logits = quantize.bf16_nodes(prepared_detector, ("class_logits",))
    masks = quantize.bf16_nodes(prepared_detector, ("mask_conv",))
    prototypes = quantize.bf16_nodes(prepared_detector, ("proto_conv",))

    assert boxes == [f"/model.23/cv2.{level}/cv2.{level}.2/Conv" for level in range(3)]
    assert classes == [f"/model.23/cv3.{level}/cv3.{level}.2/Conv" for level in range(3)]
    assert masks == [f"/model.23/cv5.{level}/cv5.{level}.2/Conv" for level in range(3)]
    # The prototypes' last convolution and the SiLU after it, and nothing before that convolution.
    assert prototypes == [f"/model.23/proto/cv3/{name}" for name in ("conv/Conv", "act/Sigmoid", "act/Mul")]
    operations = {node.name: node.op_type for node in prepared_detector.graph.node}
    # From each class embedding to its logits: the contrast, scale, bias and mask, and the text embeddings' norm and the
    # prompt mask they read; none of the network before the class convolutions.
    for level in range(3):
        head = f"/model.23/cv4.{level}/"
        assert {"Reshape", "MatMul", "Mul", "Add"} <= {operations[name] for name in logits if name.startswith(head)}
        assert {f"/prompt_mask/class_logit_{level}/keep", f"/prompt_mask/class_logit_{level}/mask"} <= set(logits)
    assert {"/text/ReduceL2", "/text/Clip", "/model.23/cv4.0/Div", "/prompt_mask/slots", "/prompt_mask/offset"} <= set(
        logits
    )
    assert not {name for name in logits if operations[name] in {"AveragePool", "Conv"}}
    assert quantize.bf16_nodes(prepared_detector, quantize.BF16_ROLES) == [
        node.name
        for node in prepared_detector.graph.node
        if node.name in {*boxes, *classes, *logits, *masks, *prototypes}
    ]


def test_bf16_nodes_reject_an_unknown_role_or_a_missing_level(load_script, prepared_detector):
    quantize = load_script("quantize")
    with pytest.raises(ValueError, match="unknown BF16 roles"):
        quantize.bf16_nodes(prepared_detector, ("concat",))

    del prepared_detector.graph.output[2]
    with pytest.raises(ValueError, match="expected the detector outputs"):
        quantize.bf16_nodes(prepared_detector, ("box_conv",))


def test_mixed_profile_marks_the_heads_and_bf16_inputs_on_a_copy(load_script, prepared_detector):
    quantize, helpers = load_script("quantize"), load_script("utils.compile_helpers")
    source = prepared_detector.SerializeToString()

    marked = quantize.apply_mixed_precision(prepared_detector, MIXED)

    assert prepared_detector.SerializeToString() == source
    marks = helpers.annotated_precisions(marked)
    regions = set(quantize.bf16_nodes(prepared_detector, quantize.BF16_ROLES))
    assert {name for name, precision in marks.items() if precision == "bfloat16"} == regions
    annotated_inputs = {node.input[0] for node in marked.graph.node if node.op_type == "AnnotatePrecision"}
    assert {"text_embeddings", "prompt_mask"} <= annotated_inputs
    assert [value.name for value in marked.graph.input] == [value.name for value in prepared_detector.graph.input]
    assert [value.name for value in marked.graph.output] == [value.name for value in prepared_detector.graph.output]


@pytest.mark.parametrize("profile_id,precision", [(BF16, "w16a16"), (W8A8, "w8a8"), (W8A16, "w8a16")])
def test_a_profile_without_regions_compiles_the_unmarked_detector(
    load_script, monkeypatch, prepared_detector, profile_id, precision
):
    quantize = load_script("quantize")
    declared = {"text_encoder": {}, "visual_prompt_encoder": {}, "detector": {"precision": precision}}
    monkeypatch.setattr(quantize, "component_parameters", lambda model_dir, profile, component: declared[component])

    assert quantize.apply_mixed_precision(prepared_detector, profile_id) is prepared_detector


@pytest.mark.parametrize(
    "profile,encoder,parameters",
    [
        (MIXED, {}, {"precision": "w8a8", "bf16_regions": ["box_conv"] * 2}),
        (MIXED, {}, {"precision": "w16a16", "bf16_regions": ["box_conv"]}),
        (MIXED, {}, {"precision": "w8a16", "bf16_regions": ["box_conv"]}),
        (MIXED, {}, {"precision": "w8a8"}),
        ("w16a16_w8a8", {}, {"precision": "w8a8", "bf16_regions": ["box_conv"]}),
        (MIXED, {"text_encoder": ["box_conv"]}, {"precision": "w8a8", "bf16_regions": ["box_conv"]}),
        (MIXED, {"visual_prompt_encoder": ["box_conv"]}, {"precision": "w8a8", "bf16_regions": ["box_conv"]}),
    ],
)
def test_bf16_regions_reject_incompatible_precision_or_profile(
    load_script, monkeypatch, prepared_detector, profile, encoder, parameters
):
    """Only a W8A8 detector of a mixed profile declares BF16 regions, and no encoder does."""
    quantize = load_script("quantize")
    declared = {
        **{component: {"bf16_regions": encoder[component]} if component in encoder else {} for component in ENCODERS},
        "detector": parameters,
    }
    monkeypatch.setattr(quantize, "component_parameters", lambda model_dir, profile_id, component: declared[component])

    with pytest.raises(ValueError):
        quantize.apply_mixed_precision(prepared_detector, profile)


class _Precision(Enum):
    # AFE's QuantizationPrecision values, for checks that run without the Model Compiler.
    INT_8 = "int8"
    BFLOAT_16 = "bfloat16"


def _quantized(*nodes):
    """A quantized model whose network yields a segment without a configuration, then each (name, precision,
    sources) node."""
    segment = SimpleNamespace(name="MLA_0", ir=SimpleNamespace())
    operations = [
        SimpleNamespace(
            name=name,
            source_node_names=sources,
            ir=SimpleNamespace(
                operation=type("Op", (), {})(),
                quant_config=SimpleNamespace(quantization_precision=SimpleNamespace(value=precision)),
            ),
        )
        for name, precision, sources in nodes
    ]
    return SimpleNamespace(_net=SimpleNamespace(iter_nodes_recursive=lambda: iter([segment, *operations])))


MARKS = {"/model.23/cv2.0/cv2.0.2/Conv": "bfloat16", "/model.23/cv2.0/cv2.0.1/conv/Conv": "int8"}


def test_precision_check_accepts_marked_operations_and_names_each_one_off_its_mark(load_script, monkeypatch):
    quantize = load_script("quantize")
    monkeypatch.setattr(importlib.import_module("afe.core.configs"), "QuantizationPrecision", _Precision)
    int8, bf16 = _Precision.INT_8, _Precision.BFLOAT_16
    quantize.require_mixed_precision(
        _quantized(("box", bf16, ["/model.23/cv2.0/cv2.0.2/Conv"]), ("unmarked", int8, ["/other"])), MARKS
    )

    with pytest.raises(RuntimeError, match="marked precision") as failed:
        quantize.require_mixed_precision(_quantized(("box", int8, ["/model.23/cv2.0/cv2.0.2/Conv"])), MARKS)
    assert "box (Op): int8, expected ['bfloat16']" in str(failed.value)

    with pytest.raises(RuntimeError, match="no quantized detector operation came from a BF16-marked source"):
        quantize.require_mixed_precision(_quantized(("trunk", int8, ["/model.23/cv2.0/cv2.0.1/conv/Conv"])), MARKS)


@pytest.mark.parametrize("archive_input", [False, True])
def test_calibration_selects_only_cal2017_and_preserves_order(tmp_path, load_script, monkeypatch, archive_input):
    calibration = load_script("calibration")
    directory = tmp_path / "dataset"
    for split, count in (("cal2017", 24), ("val2017", 5)):
        (directory / split).mkdir(parents=True)
        for index in range(count):
            (directory / split / f"{index:012}.jpg").write_text(str(index))
    dataset = directory
    if archive_input:
        dataset = tmp_path / "dataset.tgz"
        with tarfile.open(dataset, "w:gz") as archive:
            for path in reversed(sorted(directory.rglob("*.jpg"))):
                archive.add(path, arcname=path.relative_to(directory).as_posix())
    selected = calibration.calibration_names(dataset, 20)
    assert selected == calibration.calibration_names(directory, 20)
    assert len(selected) == len(set(selected)) == 20
    assert all(Path(name).parent.name == "cal2017" for name in selected)
    monkeypatch.setattr(calibration, "preprocess_image", lambda content: np.array([int(content)], np.float32))
    feeds = calibration.prepare_calibration_data(dataset, 20, np.zeros((80, 512), np.float32))
    assert [feed["images"].item() for feed in feeds] == [int(Path(name).stem) for name in selected]
    with pytest.raises(ValueError, match="cannot select"):
        calibration.calibration_names(dataset, 25)


def test_calibration_pairs_each_image_with_a_seeded_set_of_coco_prompts(load_script, monkeypatch):
    calibration = load_script("calibration")
    prompts = calibration.COCO_PROMPTS
    assert len(prompts) == len(set(prompts)) == 80
    assert (prompts[0], prompts[-1]) == ("person", "toothbrush")
    vectors = np.eye(512, dtype=np.float32)[:80]
    monkeypatch.setattr(calibration, "calibration_names", lambda dataset, count: list(range(count)))
    monkeypatch.setattr(calibration, "read_images", lambda dataset, names: dict.fromkeys(names, b""))
    monkeypatch.setattr(calibration, "preprocess_image", lambda content: np.zeros((640, 640, 3), np.float32))

    feeds = calibration.prepare_calibration_data(Path("dataset.tgz"), 20, vectors)

    counts = []
    for feed in feeds:
        assert feed["images"].shape == (1, 640, 640, 3)
        used = int(feed["prompt_mask"].sum())
        counts.append(used)
        np.testing.assert_array_equal(feed["prompt_mask"][0], np.arange(80) < used)
        # Distinct COCO prompts fill the first slots, and the others stay empty.
        chosen = feed["text_embeddings"][0, :used].argmax(axis=1)
        np.testing.assert_array_equal(vectors[chosen], feed["text_embeddings"][0, :used])
        assert len(set(chosen)) == used and not feed["text_embeddings"][0, used:].any()
    assert min(counts) >= 1 and max(counts) <= 80 and len(set(counts)) > 1
    again = calibration.prepare_calibration_data(Path("dataset.tgz"), 20, vectors)
    assert all(np.array_equal(a["text_embeddings"], b["text_embeddings"]) for a, b in zip(feeds, again, strict=True))
    with pytest.raises(ValueError, match="one prompt vector per COCO prompt"):
        calibration.prepare_calibration_data(Path("dataset.tgz"), 20, vectors[:79])


def test_calibration_letterboxes_as_ultralytics(load_script):
    calibration = load_script("calibration")
    # Ultralytics' LetterBox of a 810x1080 frame: resized to 480x640, 80 pixels of gray on each side.
    assert calibration.letterbox_geometry(810, 1080) == (640 / 1080, (480, 640), (80, 0, 80, 0))


def _text_graph(surgery, tokens=None):
    """A stand-in text encoder with the prepared interface, or another context length."""
    inputs = dict(surgery.TEXT_INPUTS)
    if tokens is not None:
        inputs = {"token_embeddings": [1, 512, 1, tokens], "eos_selector": [1, 1, 1, tokens]}
    nodes = [
        helper.make_node("Mul", ["token_embeddings", "eos_selector"], ["selected"]),
        helper.make_node("ReduceSum", ["selected", "axis"], ["class_embedding"], keepdims=1),
    ]
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "text",
            [helper.make_tensor_value_info(name, FLOAT, shape) for name, shape in inputs.items()],
            [helper.make_tensor_value_info("class_embedding", FLOAT, surgery.TEXT_OUTPUTS["class_embedding"])],
            [numpy_helper.from_array(np.array([3]), "axis")],
        ),
        opset_imports=[helper.make_opsetid("", OPSET)],
        ir_version=10,
    )
    onnx.checker.check_model(model)
    return model


def _converted(tmp_path, compiler, surgery, prepared_detector, text_graph=None):
    """The conversion outputs as content-addressed files, as a CI cache supplies them, keyed by declared name."""
    directory = tmp_path / "converted"
    directory.mkdir()
    converted = {
        name: directory / f"sha256_{index}" for index, name in enumerate(conversion_outputs(compiler.MODEL_DIR))
    }
    text, visual, detector, tokenizer, table = converted.values()
    onnx.save(text_graph or _text_graph(surgery), text)
    onnx.save(surgery.four_d_visual_prompt_encoder(_source_visual(surgery)), visual)
    onnx.save(prepared_detector, detector)
    tokenizer.write_text("{}")
    with table.open("wb") as stream:
        np.save(stream, np.zeros((4, 512), np.float32))
    return converted


def _mpk(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


def _component_mpk(path: Path, interface: dict, *, change=None) -> Path:
    """Write an MPK laid out as the compiler lays out this model: EV74 input transforms, one MLA, a terminal EV74.

    change, when given, edits the manifest first.
    """
    manifest = {
        "input_nodes": [{"name": name, "size": size} for name, size in interface["input_bytes"].items()],
        "plugins": [
            {"sequence": 1, "processor": "EV74", "config_params": {"kernel": "quantization_transform"}},
            {"sequence": 2, "processor": "MLA", "config_params": {}},
            {
                "sequence": 3,
                "processor": "EV74",
                "config_params": {"kernel": interface["output_kernel"]},
                "output_nodes": [{"size": size} for size in interface["output_bytes"]],
            },
        ],
    }
    if change is not None:
        change(manifest)
    return _mpk(path, {"model.elf": b"elf", "model_mpk.json": json.dumps(manifest).encode()})


def test_interfaces_follow_the_prepared_float32_graphs(load_script):
    helpers = load_script("utils.compile_helpers")
    assert helpers.INTERFACES["text_encoder"]["input_bytes"] == {"token_embeddings": 157696, "eos_selector": 308}
    assert helpers.INTERFACES["text_encoder"]["output_bytes"] == [2048]
    assert helpers.INTERFACES["visual_prompt_encoder"]["input_bytes"] == {"images": 4915200, "region_mask": 25600}
    assert helpers.INTERFACES["visual_prompt_encoder"]["output_bytes"] == [2048]
    assert helpers.INTERFACES["detector"]["input_bytes"] == {
        "images": 4915200,
        "text_embeddings": 163840,
        "prompt_mask": 320,
    }
    # The box distances, the class logits and the mask coefficients, each from stride 8 to 32, then the prototypes.
    assert helpers.INTERFACES["detector"]["output_bytes"] == [
        *(102400, 25600, 6400),
        *(2048000, 512000, 128000),
        *(819200, 204800, 51200),
        3276800,
    ]


@pytest.mark.parametrize(
    "change",
    [
        lambda manifest: manifest["plugins"].insert(2, {"sequence": 2, "processor": "A65", "config_params": {}}),
        lambda manifest: manifest["plugins"].insert(2, {"sequence": 2, "processor": "MLA", "config_params": {}}),
        lambda manifest: manifest["input_nodes"].pop(),
    ],
    ids=["a65-stage", "second-mla-stage", "missing-input"],
)
def test_audit_rejects_an_mpk_off_one_mla_stage_or_off_the_interface(tmp_path, load_script, change):
    helpers = load_script("utils.compile_helpers")
    interface = helpers.INTERFACES["detector"]
    helpers.audit_mpk(_component_mpk(tmp_path / "good_mpk.tar.gz", interface), "detector")

    with pytest.raises(RuntimeError):
        helpers.audit_mpk(_component_mpk(tmp_path / "bad_mpk.tar.gz", interface, change=change), "detector")


def test_compile_recipe_records_both_graphs_archives_and_prompt_assets(
    tmp_path, load_script, monkeypatch, afe_defines, prepared_detector
):
    from model_registry.artifact import validate_compile_outputs

    compiler, helpers, quantize, surgery = (
        load_script("compile"),
        load_script("utils.compile_helpers"),
        load_script("quantize"),
        load_script("surgery"),
    )
    converted = _converted(tmp_path, compiler, surgery, prepared_detector)
    text_graph, visual_graph, detector_graph, *_ = converted.values()
    published = detector_graph.read_bytes()
    imported, quantized, calibrated, compiled = [], {}, [], {}

    class Backend:
        def __init__(self, graph):
            self.graph = Path(graph)

        def quantize(self, **options):
            quantized[options["model_name"]] = {**options, "graph": self.graph}
            return self

        def compile(self, *, output_path, **options):
            directory = Path(output_path)
            directory.mkdir(parents=True)
            compiled[directory.name] = options
            name = next(name for name, values in quantized.items() if values["graph"] == self.graph)
            _component_mpk(directory / f"{name}_mpk.tar.gz", helpers.INTERFACES[directory.name])

    def importer(graph, **options):
        imported.append((Path(graph).name, hashlib.sha256(Path(graph).read_bytes()).hexdigest()))
        return graph

    def encode_prompts(text_encoder, graph, tokenizer_json, token_table):
        assert (text_encoder.graph, graph) == (text_graph, text_graph)
        assert (tokenizer_json, token_table) == (converted["tokenizer.json"], converted["token_embedding_table.npy"])
        return "prompt vectors"

    def calibration_data(dataset, count, prompt_vectors):
        calibrated.append((dataset, count, prompt_vectors))
        return [{"images": "first", "prompt_mask": "mask"}, {"images": "second", "prompt_mask": "mask"}]

    checked = []
    monkeypatch.setattr(compiler, "onnx_source", importer)
    monkeypatch.setattr(compiler, "load_model", lambda graph, target: Backend(graph))
    monkeypatch.setattr(compiler, "InputName", lambda name: ("input", name))
    monkeypatch.setattr(compiler, "encode_calibration_prompts", encode_prompts)
    monkeypatch.setattr(compiler, "prepare_calibration_data", calibration_data)
    monkeypatch.setattr(compiler, "require_mixed_precision", lambda model, marks: checked.append((model.graph, marks)))

    output = tmp_path / "build"
    manifest = compiler.compile_model(converted, output, MIXED, dataset=tmp_path / "calibration.tgz")

    result = validate_compile_outputs(
        manifest,
        output,
        model_id=compiler.MODEL_ID,
        build_profile_id=MIXED,
        compile_invocation_id=MIXED,
        component_ids=["text_encoder", "visual_prompt_encoder", "detector"],
    )
    marked = quantize.apply_mixed_precision(prepared_detector, MIXED)
    graph_hashes = {
        "text_encoder": hashlib.sha256(text_graph.read_bytes()).hexdigest(),
        "visual_prompt_encoder": hashlib.sha256(visual_graph.read_bytes()).hexdigest(),
        "detector": hashlib.sha256(marked.SerializeToString()).hexdigest(),
    }
    assert result["derived_graphs"] == [
        {"component_id": component, "sha256": sha256} for component, sha256 in graph_hashes.items()
    ]
    # The detector compiles from its marked copy under its declared name; the converted detector stays as published.
    assert imported == [
        ("sha256_0", graph_hashes["text_encoder"]),
        ("sha256_1", graph_hashes["visual_prompt_encoder"]),
        ("detector.onnx", graph_hashes["detector"]),
    ]
    assert detector_graph.read_bytes() == published
    ((checked_graph, checked_marks),) = checked
    assert checked_graph.name == "detector.onnx"
    assert checked_marks == helpers.annotated_precisions(marked)
    # Each MPK carries the model, profile and component; only the detector calibrates, with the encoded prompts.
    text_name, visual_name, detector_name = (
        f"{compiler.MODEL_ID}_{MIXED}_{component}"
        for component in ("text_encoder", "visual_prompt_encoder", "detector")
    )
    assert list(quantized) == [text_name, visual_name, detector_name]
    assert quantized[text_name]["calibration_data"] is None and quantized[visual_name]["calibration_data"] is None
    assert quantized[visual_name]["quantization_config"]["activation_quantization_scheme"] == "bfloat16"
    assert quantized[detector_name]["calibration_data"] == [
        {("input", "images"): "first", ("input", "prompt_mask"): "mask"},
        {("input", "images"): "second", ("input", "prompt_mask"): "mask"},
    ]
    assert calibrated == [(tmp_path / "calibration.tgz", 20, "prompt vectors")]
    assert compiled["text_encoder"]["layer_norm_use_fp32_intermediates"] is True
    assert "layer_norm_use_fp32_intermediates" not in compiled["visual_prompt_encoder"]
    assert "layer_norm_use_fp32_intermediates" not in compiled["detector"]
    recorded = json.loads(manifest.read_text())
    assert [item["mpk_path"] for item in recorded["outputs"]] == [
        f"text_encoder/{text_name}_mpk.tar.gz",
        f"visual_prompt_encoder/{visual_name}_mpk.tar.gz",
        f"detector/{detector_name}_mpk.tar.gz",
    ]
    # The tokenizer and the token table ship beside the archives under their declared names.
    assert result["runtime_files"] == [
        {"path": f"prompt_assets/{name}", "sha256": hashlib.sha256(converted[name].read_bytes()).hexdigest()}
        for name in ("tokenizer.json", "token_embedding_table.npy")
    ]


def _declare_detector(monkeypatch, helpers, quantize, **detector):
    """Declare each profile as w16a16 with these detector parameters, so a test needs no profile model.yaml lacks."""
    declared = helpers.component_parameters

    def parameters(model_dir, profile_id, component):
        found = declared(model_dir, BF16, component)
        return {**found, **detector} if component == "detector" else found

    monkeypatch.setattr(helpers, "component_parameters", parameters)
    monkeypatch.setattr(quantize, "component_parameters", parameters)


class _RecordingBackend:
    """A stand-in for the compiler's loaded model: it records each quantize call's graph and calibration data and
    writes an MPK with the component's interface."""

    def __init__(self, graph, helpers, quantized):
        self.graph, self.helpers, self.quantized = Path(graph), helpers, quantized

    def quantize(self, **options):
        self.quantized.append((self.graph, options["calibration_data"]))
        return self

    def compile(self, *, output_path, **options):
        directory = Path(output_path)
        directory.mkdir(parents=True)
        _component_mpk(directory / "fixture_mpk.tar.gz", self.helpers.INTERFACES[directory.name])


@pytest.mark.parametrize("profile_id,precision", [(BF16, "w16a16"), (W8A16, "w8a16")])
def test_a_profile_without_int8_activations_compiles_every_component_unmarked_without_calibration(
    tmp_path, load_script, monkeypatch, afe_defines, prepared_detector, profile_id, precision
):
    compiler, helpers, surgery = load_script("compile"), load_script("utils.compile_helpers"), load_script("surgery")
    _declare_detector(monkeypatch, helpers, load_script("quantize"), precision=precision)
    converted = _converted(tmp_path, compiler, surgery, prepared_detector)
    quantized = []
    monkeypatch.setattr(compiler, "onnx_source", lambda graph, **options: graph)
    monkeypatch.setattr(compiler, "load_model", lambda graph, target: _RecordingBackend(graph, helpers, quantized))
    monkeypatch.setattr(
        compiler, "encode_calibration_prompts", lambda *arguments: pytest.fail(f"{precision} calibrates")
    )

    compiler.compile_model(converted, tmp_path / "build", profile_id)

    assert quantized == [
        (converted["text_encoder.onnx"], None),
        (converted["visual_prompt_encoder.onnx"], None),
        (converted["detector.onnx"], None),
    ]


def test_w8a8_profile_calibrates_the_unmarked_detector(
    tmp_path, load_script, monkeypatch, afe_defines, prepared_detector
):
    compiler, helpers, surgery = load_script("compile"), load_script("utils.compile_helpers"), load_script("surgery")
    _declare_detector(
        monkeypatch, helpers, load_script("quantize"), precision="w8a8", calibration_samples=20, calibration_bins=2048
    )
    converted = _converted(tmp_path, compiler, surgery, prepared_detector)
    quantized = []
    monkeypatch.setattr(compiler, "onnx_source", lambda graph, **options: graph)
    monkeypatch.setattr(compiler, "load_model", lambda graph, target: _RecordingBackend(graph, helpers, quantized))
    monkeypatch.setattr(compiler, "InputName", lambda name: ("input", name))
    monkeypatch.setattr(compiler, "encode_calibration_prompts", lambda *arguments: "prompt vectors")
    monkeypatch.setattr(
        compiler,
        "prepare_calibration_data",
        lambda dataset, count, vectors: [{"images": count, "prompt_mask": vectors}],
    )
    monkeypatch.setattr(compiler, "require_mixed_precision", lambda *arguments: pytest.fail("no BF16 marks to check"))

    compiler.compile_model(converted, tmp_path / "build", W8A8, dataset=tmp_path / "calibration.tgz")

    # The converted detector, unmarked, calibrates on the encoded prompts; the encoders do not calibrate.
    assert quantized == [
        (converted["text_encoder.onnx"], None),
        (converted["visual_prompt_encoder.onnx"], None),
        (converted["detector.onnx"], [{("input", "images"): 20, ("input", "prompt_mask"): "prompt vectors"}]),
    ]


def test_compile_rejects_parameters_that_do_not_describe_the_converted_graphs(tmp_path, load_script, prepared_detector):
    compiler, surgery = load_script("compile"), load_script("surgery")
    converted = _converted(tmp_path, compiler, surgery, prepared_detector, _text_graph(surgery, tokens=16))

    with pytest.raises(ValueError, match="text_encoder context_tokens 77, graph 16"):
        compiler.compile_model(converted, tmp_path / "build", BF16)
    assert not (tmp_path / "build").exists()


@pytest.mark.parametrize("encoder", ENCODERS)
def test_compile_rejects_an_encoder_off_bf16(tmp_path, load_script, monkeypatch, prepared_detector, encoder):
    compiler, helpers, surgery = load_script("compile"), load_script("utils.compile_helpers"), load_script("surgery")
    converted = _converted(tmp_path, compiler, surgery, prepared_detector)
    declared = helpers.component_parameters

    def parameters(model_dir, profile_id, component):
        found = declared(model_dir, profile_id, component)
        return {**found, "precision": "w8a8"} if component == encoder else found

    monkeypatch.setattr(helpers, "component_parameters", parameters)

    with pytest.raises(ValueError, match=f"{encoder} compiles BF16"):
        compiler.compile_model(converted, tmp_path / "build", BF16)
    assert not (tmp_path / "build").exists()


def test_compile_requires_a_calibration_dataset_before_writing(tmp_path, load_script, prepared_detector):
    compiler, surgery = load_script("compile"), load_script("surgery")
    converted = _converted(tmp_path, compiler, surgery, prepared_detector)

    with pytest.raises(ValueError, match="requires --dataset"):
        compiler.compile_model(converted, tmp_path / "build", MIXED, None)
    assert not (tmp_path / "build").exists()


def test_calibration_prompts_run_once_per_prompt_channels_last_and_are_cached(tmp_path, load_script, monkeypatch):
    import contextlib

    compiler, surgery = load_script("compile"), load_script("surgery")
    monkeypatch.setitem(
        sys.modules, "jax", SimpleNamespace(default_matmul_precision=lambda _: contextlib.nullcontext())
    )
    monkeypatch.setenv("YOLOE_PROMPT_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(compiler, "InputName", str)
    prompts = [str(index) for index in range(5)]
    monkeypatch.setattr(compiler, "COCO_PROMPTS", prompts)
    token_ids = np.zeros((5, surgery.CONTEXT_TOKENS), np.int64)
    token_ids[:, 0], token_ids[:, 1] = np.arange(5), 9
    monkeypatch.setattr(compiler, "tokenize", lambda prompts, tokenizer_json: token_ids)
    graph, tokenizer, table = tmp_path / "text.onnx", tmp_path / "tokenizer.json", tmp_path / "table.npy"
    graph.write_bytes(b"first-graph")
    tokenizer.write_bytes(b"tokenizer")
    np.save(table, np.eye(10, 512, dtype=np.float32))
    calls = []

    class Encoder:
        def execute(self, *, inputs, use_jax):
            embeddings, selector = inputs["token_embeddings"], inputs["eos_selector"]
            assert embeddings.shape == (1, 1, 77, 512) and selector.shape == (1, 1, 77, 1) and use_jax
            calls.append(embeddings)
            # The first token's embedding, as [1, 1, 1, 512].
            return [embeddings[:, :, :1, :]]

    def encode():
        return compiler.encode_calibration_prompts(Encoder(), graph, tokenizer, table)

    first = encode()
    np.testing.assert_array_equal(first, np.eye(10, 512, dtype=np.float32)[:5])
    assert len(calls) == 5
    np.testing.assert_array_equal(encode(), first)
    assert len(calls) == 5  # A second compile of the same graph reuses the vectors.
    graph.write_bytes(b"changed-graph")
    encode()
    assert len(calls) == 10


def test_compiled_components_are_entirely_on_mla(compiled: Path, load_script):
    from model_utils.compile import read_mpk_manifest

    helpers = load_script("utils.compile_helpers")
    names, processors = {}, {}
    for component in helpers.COMPONENTS:
        (archive,) = (compiled / component).glob("*_mpk.tar.gz")
        helpers.audit_mpk(archive, component)
        manifest = read_mpk_manifest(archive)[1]
        names[component] = [row["name"] for row in manifest["input_nodes"]]
        processors[component] = [str(plugin.get("processor", "")).upper() for plugin in manifest["plugins"]]
    assert names == {
        "text_encoder": ["token_embeddings", "eos_selector"],
        "visual_prompt_encoder": ["images", "region_mask"],
        "detector": ["images", "text_embeddings", "prompt_mask"],
    }
    for component, stages in processors.items():
        assert stages.count("MLA") == 1 and "A65" not in stages, (component, stages)
