"""Checks of the surgery's cut on a small graph, the quantization and calibration recipe, the compile outputs with
their numerical fidelity, and the compiled MPK.

Adapted from models/yoloe_26s_seg/tests/build/test_compile.py. The cut on the real graph is checked against
Ultralytics in test_conversion.py, where Ultralytics is installed.
"""

import copy
import hashlib
import importlib
import io
import json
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
BF16, INT8, MIXED, W8A16 = "w16a16", "w8a8", "w8a8_mixed", "w8a16"
# The stand-in graph's class feature width, and the anchors its stand-in proposal filter keeps per level.
FEATURES = 8
KEPT = 6


def _source_graph(surgery, seed=0, proposal_channels=1):
    """A graph shaped like the exported one at its heads: per level the LRPC head's box convolution on a box branch,
    a class feature, and the mask coefficient branch's last convolution; at strides 8 and 16 the proposal convolution,
    read at its first channel, and the vocabulary layer on the gathered anchors, at stride 32 the vocabulary
    convolution; the prototypes' last convolution and SiLU; then a stand-in for upstream's decode. Pools and 1x1
    convolutions stand in for the network; only names, shapes and wiring matter. The channel Gather feeds nothing,
    where upstream's feeds the proposal filter (Sigmoid, threshold, NonZero); the cut removes both alike."""
    rng = np.random.default_rng(seed)
    nodes, initializers = [], []
    head = "/model.23"

    def constant(name, value):
        initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def conv(name, source, output, channels, width):
        weight = constant(f"{name}/weight", rng.normal(size=(channels, width, 1, 1)).astype(np.float32))
        nodes.append(helper.make_node("Conv", [source, weight], [output], name=name))
        return output

    scored = []
    for level, (stride, grid) in enumerate(zip(surgery.STRIDES, surgery.GRIDS, strict=True)):
        pooled = f"/pooled_{level}"
        nodes.append(
            helper.make_node("AveragePool", ["images"], [pooled], kernel_shape=[stride] * 2, strides=[stride] * 2)
        )
        boxes = conv(f"{head}/cv2.{level}/trunk", pooled, f"/box_branch_{level}", 8, 3)
        conv(f"{head}/lrpc.{level}/loc/Conv", boxes, f"{head}/lrpc.{level}/loc/Conv_output_0", 4, 8)
        # The class branch ends with a convolution and its SiLU, a Sigmoid and the Mul by it.
        trunk = f"{head}/cv3.{level}/cv3.{level}.1/cv3.{level}.1.1"
        conv(f"{trunk}/conv/Conv", pooled, f"{trunk}/conv/Conv_output_0", FEATURES, 3)
        feature = f"{trunk}/act/Mul_output_0"
        nodes += [
            helper.make_node(
                "Sigmoid",
                [f"{trunk}/conv/Conv_output_0"],
                [f"{trunk}/act/Sigmoid_output_0"],
                name=f"{trunk}/act/Sigmoid",
            ),
            helper.make_node(
                "Mul",
                [f"{trunk}/conv/Conv_output_0", f"{trunk}/act/Sigmoid_output_0"],
                [feature],
                name=f"{trunk}/act/Mul",
            ),
        ]
        conv(f"{head}/cv5.{level}/cv5.{level}.2/Conv", pooled, f"{head}/cv5.{level}/cv5.{level}.2/Conv_output_0", 32, 3)
        if level == surgery.VOCABULARY_LEVEL:
            conv(f"{head}/lrpc.{level}/vocab/Conv", feature, f"{head}/lrpc.{level}/vocab/Conv_output_0", 4585, FEATURES)
            continue
        proposals = conv(
            f"{head}/lrpc.{level}/pf/Conv",
            feature,
            f"{head}/lrpc.{level}/pf/Conv_output_0",
            proposal_channels,
            FEATURES,
        )
        layer = f"{head}/lrpc.{level}"
        # Upstream's proposal filter reads the convolution's first channel.
        nodes.append(
            helper.make_node(
                "Gather",
                [proposals, constant(f"{layer}/channel", np.array(0))],
                [f"{layer}/proposal"],
                axis=1,
                name=f"{layer}/Gather",
            )
        )
        weight = constant(f"{layer}/vocab/weight", rng.normal(size=(FEATURES, 4585)).astype(np.float32))
        bias = constant(f"{layer}/vocab/bias", rng.normal(size=4585).astype(np.float32))
        nodes += [
            helper.make_node(
                "Reshape",
                [feature, constant(f"{layer}/flat", [1, FEATURES, -1])],
                [f"{layer}/flat_out"],
                name=f"{layer}/Reshape",
            ),
            helper.make_node(
                "Transpose", [f"{layer}/flat_out"], [f"{layer}/anchors"], perm=[0, 2, 1], name=f"{layer}/Transpose"
            ),
            helper.make_node(
                "Gather",
                [f"{layer}/anchors", constant(f"{layer}/kept", np.arange(KEPT))],
                [f"{layer}/proposed"],
                axis=1,
                name=f"{layer}/Gather_1",
            ),
            helper.make_node(
                "MatMul", [f"{layer}/proposed", weight], [f"{layer}/logits"], name=f"{layer}/vocab/MatMul"
            ),
            helper.make_node("Add", [bias, f"{layer}/logits"], [f"{layer}/scored"], name=f"{layer}/vocab/Add"),
        ]
        scored.append(f"{layer}/scored")
    # Proto26's last convolution and its SiLU, at stride 4, which upstream exports as output1.
    proto = f"{head}/proto/cv3"
    nodes.append(helper.make_node("AveragePool", ["images"], ["/pooled_proto"], kernel_shape=[4, 4], strides=[4, 4]))
    conv(f"{proto}/conv/Conv", "/pooled_proto", f"{proto}/conv/Conv_output_0", 32, 3)
    nodes += [
        helper.make_node(
            "Sigmoid", [f"{proto}/conv/Conv_output_0"], [f"{proto}/act/Sigmoid_output_0"], name=f"{proto}/act/Sigmoid"
        ),
        helper.make_node(
            "Mul",
            [f"{proto}/conv/Conv_output_0", f"{proto}/act/Sigmoid_output_0"],
            [surgery.PROTO_HEAD],
            name=f"{proto}/act/Mul",
        ),
        # A stand-in for upstream's decode of the kept anchors, which the cut removes.
        helper.make_node("Concat", scored, ["output0"], axis=1, name="/decode"),
    ]
    outputs = [
        helper.make_tensor_value_info("output0", FLOAT, [1, 4 + 4585 + 32, "anchors"]),
        helper.make_tensor_value_info(surgery.PROTO_HEAD, FLOAT, [1, 32, 160, 160]),
    ]
    inputs = [helper.make_tensor_value_info("images", FLOAT, [1, 3, 640, 640])]
    model = helper.make_model(
        helper.make_graph(nodes, "yoloe_pf", inputs, outputs, initializers),
        opset_imports=[helper.make_opsetid("", OPSET)],
        ir_version=10,
    )
    onnx.checker.check_model(model)
    return model


def _values(model, names):
    """The model's values of these names on a seeded image, by name."""
    probe = copy.deepcopy(model)
    del probe.graph.output[:]
    probe.graph.output.extend(helper.make_tensor_value_info(name, FLOAT, None) for name in names)
    image = np.random.default_rng(1).random((1, 3, 640, 640), dtype=np.float32)
    return dict(zip(names, ReferenceEvaluator(probe).run(None, {"images": image}), strict=True))


NAMES = [f"name {index}" for index in range(4585)]


@pytest.fixture
def surgery(load_script):
    return load_script("surgery")


@pytest.fixture
def prepared(surgery, tmp_path):
    """The cut stand-in graph and its vocabulary file, as prepare_model writes them."""
    source = tmp_path / "export.onnx"
    onnx.save(_source_graph(surgery), source)
    return surgery.prepare_model(source, NAMES, tmp_path / "prepared")


@pytest.fixture
def prepared_graph(prepared):
    return onnx.load(prepared[0])


def test_cut_keeps_the_raw_heads_and_moves_the_vocabulary_to_the_host(surgery, prepared):
    source = _source_graph(surgery)
    head = "/model.23"
    heads = {
        **{f"bbox_{level}": f"{head}/lrpc.{level}/loc/Conv_output_0" for level in range(3)},
        **{f"proposal_logit_{level}": f"{head}/lrpc.{level}/pf/Conv_output_0" for level in range(2)},
        **{
            f"class_feature_{level}": f"{head}/cv3.{level}/cv3.{level}.1/cv3.{level}.1.1/act/Mul_output_0"
            for level in range(2)
        },
        "class_logit_2": f"{head}/lrpc.2/vocab/Conv_output_0",
        **{f"mask_coeff_{level}": f"{head}/cv5.{level}/cv5.{level}.2/Conv_output_0" for level in range(3)},
        "mask_proto": "output1",
    }
    expected = _values(source, list(heads.values()))
    graph_path, vocabulary_path = prepared
    model = onnx.load(graph_path)

    actual = _values(model, list(surgery.OUTPUTS))

    assert [value.name for value in model.graph.input] == ["images"]
    shapes = [(value.name, [d.dim_value for d in value.type.tensor_type.shape.dim]) for value in model.graph.output]
    assert shapes == list(surgery.output_shapes(FEATURES).items())
    assert list(surgery.OUTPUTS) == list(heads)
    for name, value in heads.items():
        np.testing.assert_array_equal(actual[name], expected[value], err_msg=name)
    # Upstream's proposal filter, vocabulary layers of strides 8 and 16 and decode are gone.
    assert not {node.op_type for node in model.graph.node} & {"Gather", "MatMul", "Transpose", "Concat"}
    initializers = {item.name: numpy_helper.to_array(item) for item in source.graph.initializer}
    with np.load(vocabulary_path, allow_pickle=False) as saved:
        assert saved["names"].tolist() == NAMES
        for level in range(2):
            np.testing.assert_array_equal(saved[f"weight_{level}"], initializers[f"{head}/lrpc.{level}/vocab/weight"])
            np.testing.assert_array_equal(saved[f"bias_{level}"], initializers[f"{head}/lrpc.{level}/vocab/bias"])
            assert saved[f"weight_{level}"].dtype == saved[f"bias_{level}"].dtype == np.float32


def test_cut_keeps_only_the_proposal_channel_upstream_reads(surgery, tmp_path):
    source = _source_graph(surgery, proposal_channels=3)
    path = tmp_path / "export.onnx"
    onnx.save(source, path)
    convs = [f"/model.23/lrpc.{level}/pf/Conv_output_0" for level in range(2)]
    expected = _values(source, convs)

    graph_path, _ = surgery.prepare_model(path, NAMES, tmp_path / "prepared")

    model = onnx.load(graph_path)
    actual = _values(model, ["proposal_logit_0", "proposal_logit_1"])
    for level, conv in enumerate(convs):
        np.testing.assert_array_equal(actual[f"proposal_logit_{level}"], expected[conv][:, :1])
    shapes = {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in model.graph.output}
    assert shapes["proposal_logit_0"] == [1, 1, 80, 80] and shapes["proposal_logit_1"] == [1, 1, 40, 40]


def _read_at_channel_1(model):
    (index,) = [item for item in model.graph.initializer if item.name == "/model.23/lrpc.1/channel"]
    index.CopyFrom(numpy_helper.from_array(np.array(1), index.name))


def _gathered_on_axis_0(model):
    (gather,) = [node for node in model.graph.node if node.name == "/model.23/lrpc.1/Gather"]
    gather.attribute[0].i = 0


def _read_twice(model):
    model.graph.node.append(
        helper.make_node("Identity", ["/model.23/lrpc.1/pf/Conv_output_0"], ["/second_reader"], name="/second_reader")
    )


def _read_without_gather(model):
    # The graph before the channel pick: nothing reads the convolution through a Gather.
    model.graph.node.remove(next(node for node in model.graph.node if node.name == "/model.23/lrpc.1/Gather"))


def _used_as_gather_indices(model):
    (gather,) = [node for node in model.graph.node if node.name == "/model.23/lrpc.1/Gather"]
    gather.input[0], gather.input[1] = "/model.23/lrpc.1/channel", gather.input[0]


@pytest.mark.parametrize(
    "rewire", [_read_at_channel_1, _gathered_on_axis_0, _read_twice, _read_without_gather, _used_as_gather_indices]
)
def test_cut_rejects_a_proposal_convolution_not_read_at_its_first_channel_alone(surgery, tmp_path, rewire):
    model = _source_graph(surgery, proposal_channels=3)
    rewire(model)
    source = tmp_path / "export.onnx"
    onnx.save(model, source)

    with pytest.raises(ValueError, match="lrpc.1/pf/Conv is not read at channel 0 alone"):
        surgery.prepare_model(source, NAMES, tmp_path / "prepared")


def test_vocabulary_file_is_the_same_bytes_for_the_same_graph(surgery, prepared, tmp_path):
    source = tmp_path / "export.onnx"

    _, again = surgery.prepare_model(source, NAMES, tmp_path / "again")

    assert again.read_bytes() == prepared[1].read_bytes()


@pytest.mark.parametrize(
    "node",
    [
        "/model.23/lrpc.1/loc/Conv",
        "/model.23/lrpc.0/pf/Conv",
        "/model.23/lrpc.1/vocab/MatMul",
        "/model.23/lrpc.2/vocab/Conv",
        "/model.23/cv5.0/cv5.0.2/Conv",
        "/model.23/proto/cv3/act/Mul",
    ],
)
def test_cut_rejects_a_graph_without_a_head(surgery, tmp_path, node):
    model = _source_graph(surgery)
    (found,) = [item for item in model.graph.node if item.name == node]
    found.name += "_renamed"
    if node.endswith("act/Mul"):
        found.op_type = "Add"
    source = tmp_path / "export.onnx"
    onnx.save(model, source)

    with pytest.raises(ValueError, match="Unsupported YOLOE-26 graph"):
        surgery.prepare_model(source, NAMES, tmp_path / "prepared")


def test_cut_rejects_a_vocabulary_layer_off_the_class_feature(surgery, tmp_path):
    model = _source_graph(surgery)
    (reshape,) = [item for item in model.graph.node if item.name == "/model.23/lrpc.0/Reshape"]
    reshape.input[0] = "/box_branch_0"
    source = tmp_path / "export.onnx"
    onnx.save(model, source)

    with pytest.raises(ValueError, match="does not score the class feature"):
        surgery.prepare_model(source, NAMES, tmp_path / "prepared")


def test_cut_requires_the_4585_distinct_names(surgery, tmp_path):
    source = tmp_path / "export.onnx"
    onnx.save(_source_graph(surgery), source)

    with pytest.raises(ValueError, match="4584 names"):
        surgery.prepare_model(source, NAMES[:-1], tmp_path / "prepared")
    with pytest.raises(ValueError, match="names"):
        surgery.prepare_model(source, [*NAMES[:-1], NAMES[0]], tmp_path / "prepared")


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


INT8_WEIGHTS = ("int", {"asymmetric": False, "per_channel": True, "bits": 8})
INT8_CONFIG = {
    "activation_quantization_scheme": ("int", {"asymmetric": True, "per_channel": False, "bits": 8}),
    "weight_quantization_scheme": INT8_WEIGHTS,
    "calibration_method": ("histogram_mse", 2048),
    "biascorr_type": "regular",
}
# Each profile's configuration, at the precisions the YOLO26 siblings ship (models/yolo26n/scripts/quantize.py).
CONFIGS = {
    BF16: {
        "activation_quantization_scheme": "bfloat16",
        "weight_quantization_scheme": "bfloat16",
        "calibration_method": "skip",
    },
    INT8: INT8_CONFIG,
    MIXED: INT8_CONFIG,
    W8A16: {
        "activation_quantization_scheme": "bfloat16",
        "weight_quantization_scheme": INT8_WEIGHTS,
        "calibration_method": "skip",
        "per_token_quant": True,
    },
}


@pytest.mark.parametrize("profile_id", list(CONFIGS))
def test_each_profile_has_its_quantization(load_script, afe_defines, profile_id):
    """Profiles commented out in model.yaml skip."""
    quantize = load_script("quantize")
    from model_registry.errors import ValidationError

    try:
        parameters = quantize.component_parameters(quantize.MODEL_DIR, profile_id, "model")
    except ValidationError:
        pytest.skip(f"model.yaml does not declare {profile_id}")

    assert quantize.quantization_config(parameters) == CONFIGS[profile_id]
    # Only a model with INT8 activations calibrates, on 20 images.
    calibrates = CONFIGS[profile_id]["calibration_method"] != "skip"
    assert parameters.get("calibration_samples") == (20 if calibrates else None)


def test_quantization_rejects_an_unknown_precision(load_script, afe_defines):
    with pytest.raises(ValueError, match="unsupported precision: w4a8"):
        load_script("quantize").quantization_config({"precision": "w4a8"})


def test_bf16_nodes_find_each_role_at_every_level(load_script, prepared_graph):
    quantize = load_script("quantize")

    found = {role: quantize.bf16_nodes(prepared_graph, (role,)) for role in quantize.BF16_ROLES}

    silu = ("conv/Conv", "act/Sigmoid", "act/Mul")
    assert found == {
        "box_conv": [f"/model.23/lrpc.{level}/loc/Conv" for level in range(3)],
        "proposal_conv": [f"/model.23/lrpc.{level}/pf/Conv" for level in range(2)],
        # The class branch's last convolution and its SiLU, and nothing before that convolution.
        "feature_conv": [
            f"/model.23/cv3.{level}/cv3.{level}.1/cv3.{level}.1.1/{name}" for level in range(2) for name in silu
        ],
        "vocabulary_conv": ["/model.23/lrpc.2/vocab/Conv"],
        "mask_conv": [f"/model.23/cv5.{level}/cv5.{level}.2/Conv" for level in range(3)],
        "proto_conv": [f"/model.23/proto/cv3/{name}" for name in silu],
    }
    every = quantize.bf16_nodes(prepared_graph, quantize.BF16_ROLES)
    assert every == [node.name for node in prepared_graph.graph.node if node.name in set().union(*found.values())]


def test_bf16_nodes_reject_an_unknown_role_or_a_missing_output(load_script, prepared_graph):
    quantize = load_script("quantize")
    with pytest.raises(ValueError, match="unknown BF16 roles"):
        quantize.bf16_nodes(prepared_graph, ("class_logits",))

    del prepared_graph.graph.output[2]
    with pytest.raises(ValueError, match="expected the outputs"):
        quantize.bf16_nodes(prepared_graph, ("box_conv",))


ALL_ROLES = ["box_conv", "proposal_conv", "feature_conv", "vocabulary_conv", "mask_conv", "proto_conv"]


def _profile(monkeypatch, quantize, parameters):
    monkeypatch.setattr(quantize, "component_parameters", lambda model_dir, profile_id, component: parameters)


def test_mixed_profile_marks_its_regions_on_a_copy(load_script, monkeypatch, prepared_graph):
    quantize, helpers = load_script("quantize"), load_script("utils.compile_helpers")
    regions = list(quantize.BF16_ROLES)
    _profile(monkeypatch, quantize, {"precision": "w8a8", "bf16_regions": regions})
    source = prepared_graph.SerializeToString()

    marked = quantize.apply_mixed_precision(prepared_graph, MIXED)

    assert prepared_graph.SerializeToString() == source
    marks = helpers.annotated_precisions(marked)
    assert {name for name, precision in marks.items() if precision == "bfloat16"} == set(
        quantize.bf16_nodes(prepared_graph, regions)
    )
    assert [value.name for value in marked.graph.output] == [value.name for value in prepared_graph.graph.output]


@pytest.mark.parametrize("profile_id", [BF16, INT8, W8A16])
def test_a_profile_without_regions_compiles_the_unmarked_graph(load_script, monkeypatch, prepared_graph, profile_id):
    quantize = load_script("quantize")
    _profile(monkeypatch, quantize, {"precision": profile_id})

    assert quantize.apply_mixed_precision(prepared_graph, profile_id) is prepared_graph


@pytest.mark.parametrize(
    "profile,parameters",
    [
        (MIXED, {"precision": "w8a8", "bf16_regions": ["box_conv", *ALL_ROLES]}),
        (MIXED, {"precision": "w16a16", "bf16_regions": ALL_ROLES}),
        (MIXED, {"precision": "w8a16", "bf16_regions": ALL_ROLES}),
        (MIXED, {"precision": "w8a8"}),
        (INT8, {"precision": "w8a8", "bf16_regions": ALL_ROLES}),
        # A head left out would leave the model in INT8 while the others leave it in BF16.
        (MIXED, {"precision": "w8a8", "bf16_regions": ALL_ROLES[:-1]}),
    ],
)
def test_bf16_regions_reject_incompatible_precision_or_profile(
    load_script, monkeypatch, prepared_graph, profile, parameters
):
    """Only a W8A8 model of a mixed profile declares BF16 regions, a mixed profile always does, and it marks every
    head: Neat returns the outputs of one dequantize or cast stage only, so a model whose heads leave it in INT8 and
    BF16 returns some of its outputs (measured on the DevKit, 2026-12-26: 3 of 12)."""
    quantize = load_script("quantize")
    _profile(monkeypatch, quantize, parameters)

    with pytest.raises(ValueError):
        quantize.apply_mixed_precision(prepared_graph, profile)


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


MARKS = {"/model.23/lrpc.0/loc/Conv": "bfloat16", "/model.23/cv2.0/trunk": "int8"}


def test_precision_check_accepts_marked_operations_and_names_each_one_off_its_mark(load_script, monkeypatch):
    quantize = load_script("quantize")
    monkeypatch.setattr(importlib.import_module("afe.core.configs"), "QuantizationPrecision", _Precision)
    int8, bf16 = _Precision.INT_8, _Precision.BFLOAT_16
    quantize.require_mixed_precision(
        _quantized(("box", bf16, ["/model.23/lrpc.0/loc/Conv"]), ("unmarked", int8, ["/other"])), MARKS
    )

    with pytest.raises(RuntimeError, match="marked precision") as failed:
        quantize.require_mixed_precision(_quantized(("box", int8, ["/model.23/lrpc.0/loc/Conv"])), MARKS)
    assert "box (Op): int8, expected ['bfloat16']" in str(failed.value)

    with pytest.raises(RuntimeError, match="no quantized operation came from a BF16-marked source"):
        quantize.require_mixed_precision(_quantized(("trunk", int8, ["/model.23/cv2.0/trunk"])), MARKS)


def _dataset(root: Path, counts: dict[str, int]) -> Path:
    for split, count in counts.items():
        (root / split).mkdir(parents=True)
        for index in range(count):
            (root / split / f"{index:012}.jpg").write_text(str(index))
    return root


@pytest.mark.parametrize("archive_input", [False, True])
def test_calibration_selects_only_cal2017_and_preserves_order(tmp_path, load_script, monkeypatch, archive_input):
    calibration = load_script("calibration")
    directory = _dataset(tmp_path / "dataset", {"cal2017": 24, "val2017": 5})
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
    monkeypatch.setattr(
        calibration, "preprocess_image", lambda content: np.full((640, 640, 3), int(content), np.float32)
    )
    feeds = calibration.prepare_calibration_data(dataset, 20)
    # One NHWC image per feed, in selection order, for the graph's one input.
    assert [list(feed) for feed in feeds] == [["images"]] * 20
    assert {feed["images"].shape for feed in feeds} == {(1, 640, 640, 3)}
    assert [int(feed["images"][0, 0, 0, 0]) for feed in feeds] == [int(Path(name).stem) for name in selected]
    with pytest.raises(ValueError, match="cannot select"):
        calibration.calibration_names(dataset, 25)


def test_fidelity_samples_are_the_declared_seeded_draw(tmp_path, load_script, monkeypatch):
    """model.yaml's selection: seed 42, offset 0, five cal2017 images in the order the seed shuffles them."""
    calibration = load_script("calibration")
    dataset = _dataset(tmp_path / "dataset", {"cal2017": 12, "val2017": 3})
    monkeypatch.setattr(
        calibration, "preprocess_image", lambda content: np.full((640, 640, 3), int(content), np.float32)
    )

    samples = calibration.fidelity_samples(dataset)

    assert [int(sample[0, 0, 0]) for sample in samples] == [7, 5, 2, 8, 9]
    assert {sample.shape for sample in samples} == {(640, 640, 3)}


def test_calibration_letterboxes_as_ultralytics(load_script):
    calibration = load_script("calibration")
    # Ultralytics' LetterBox of a 810x1080 frame: resized to 480x640, 80 pixels of gray on each side.
    assert calibration.letterbox_geometry(810, 1080) == (640 / 1080, (480, 640), (80, 0, 80, 0))


def _mpk(path: Path, interface: dict) -> Path:
    """An MPK laid out as the compiler lays out this model: an EV74 input transform, one MLA, a terminal EV74."""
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
    content = json.dumps(manifest).encode()
    with tarfile.open(path, "w:gz") as archive:
        for name, data in (("model.elf", b"elf"), ("model_mpk.json", content)):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return path


def test_interface_follows_the_prepared_float32_graph(load_script, prepared_graph):
    helpers = load_script("utils.compile_helpers")

    interface = helpers.interface(*helpers.graph_shapes(prepared_graph))

    assert interface["input_bytes"] == {"images": 4915200}
    # Boxes per level, proposals and class features at strides 8 and 16, stride 32's vocabulary logits, mask
    # coefficients per level, then the prototypes.
    assert interface["output_bytes"] == [
        *(102400, 25600, 6400),
        *(25600, 6400),
        *(25600 * FEATURES, 6400 * FEATURES),
        1600 * 4585,
        *(819200, 204800, 51200),
        3276800,
    ]


def _converted(tmp_path, compiler, prepared):
    """The conversion outputs as content-addressed files, as a CI cache supplies them, keyed by declared name."""
    directory = tmp_path / "converted"
    directory.mkdir()
    converted = {}
    for index, (name, source) in enumerate(zip(conversion_outputs(compiler.MODEL_DIR), prepared, strict=True)):
        converted[name] = directory / f"sha256_{index}"
        converted[name].write_bytes(source.read_bytes())
    return converted


class _Backend:
    """A stand-in for the compiler's loaded model: it records quantize and compile calls, writes an MPK with the
    graph's interface, and executes as the source graph does, channels-last."""

    def __init__(self, graph, helpers, record):
        self.graph, self.helpers, self.record = Path(graph), helpers, record

    def quantize(self, **options):
        # The bytes too: a marked graph lives in the compile's temporary directory.
        quantized = {**options, "graph": self.graph, "graph_bytes": self.graph.read_bytes()}
        self.record.setdefault("quantized", []).append(quantized)
        return self

    def execute(self, *, inputs, use_jax):
        (image,) = inputs.values()
        # The converted graph: ONNX's reference runtime has no AnnotatePrecision, which only marks precision.
        model = onnx.load(self.record["converted"])
        outputs = ReferenceEvaluator(model).run(None, {"images": image.transpose(0, 3, 1, 2)})
        self.record.setdefault("executed", []).append(image)
        return [value.transpose(0, 2, 3, 1) for value in outputs]

    def compile(self, *, output_path, **options):
        directory = Path(output_path)
        directory.mkdir(parents=True)
        self.record["compiled"] = options
        name = self.record["quantized"][-1]["model_name"]
        _mpk(
            directory / f"{name}_mpk.tar.gz", self.helpers.interface(*self.helpers.graph_shapes(onnx.load(self.graph)))
        )


def _compile(tmp_path, load_script, monkeypatch, prepared, profile_id, parameters, dataset):
    compiler, helpers = load_script("compile"), load_script("utils.compile_helpers")
    quantize = load_script("quantize")
    converted = _converted(tmp_path, compiler, prepared)
    record = {"checked": [], "converted": converted["model.onnx"]}
    monkeypatch.setattr(quantize, "component_parameters", lambda model_dir, profile, component: parameters)
    monkeypatch.setattr(compiler, "component_parameters", lambda model_dir, profile, component: parameters)
    monkeypatch.setattr(compiler, "onnx_source", lambda graph, **options: graph)
    monkeypatch.setattr(compiler, "load_model", lambda graph, target: _Backend(graph, helpers, record))
    monkeypatch.setattr(compiler, "InputName", lambda name: ("input", name))
    monkeypatch.setattr(
        compiler,
        "prepare_calibration_data",
        lambda path, count: [{"images": f"image {index}"} for index in range(count)],
    )
    images = [np.random.default_rng(index).random((640, 640, 3), dtype=np.float32) for index in range(5)]
    monkeypatch.setattr(compiler, "fidelity_samples", lambda path: images)
    monkeypatch.setattr(compiler, "require_mixed_precision", lambda model, marks: record["checked"].append(marks))
    output = tmp_path / "build"

    manifest = compiler.compile_model(converted, output, profile_id, dataset, tmp_path / "fidelity")

    return compiler, helpers, quantize, converted, record, output, manifest


def test_mixed_compile_records_the_marked_graph_the_archive_the_vocabulary_and_fidelity(
    tmp_path, load_script, monkeypatch, afe_defines, prepared
):
    from model_registry.artifact import validate_compile_outputs

    parameters = {"precision": "w8a8", "calibration_samples": 20, "calibration_bins": 2048, "bf16_regions": ALL_ROLES}
    published = prepared[0].read_bytes()

    compiler, helpers, quantize, converted, record, output, manifest = _compile(
        tmp_path, load_script, monkeypatch, prepared, MIXED, parameters, tmp_path / "calibration"
    )

    result = validate_compile_outputs(
        manifest,
        output,
        model_id=compiler.MODEL_ID,
        build_profile_id=MIXED,
        compile_invocation_id=MIXED,
        component_ids=["model"],
    )
    marked = quantize.apply_mixed_precision(onnx.load(prepared[0]), MIXED)
    (quantized,) = record["quantized"]
    # The model compiles from its marked copy under its declared name; the converted graph stays as published.
    assert quantized["graph"].name == "model.onnx"
    assert quantized["graph_bytes"] == marked.SerializeToString()
    assert converted["model.onnx"].read_bytes() == published
    assert record["checked"] == [helpers.annotated_precisions(marked)]
    assert quantized["model_name"] == f"{compiler.MODEL_ID}_{MIXED}"
    assert quantized["calibration_data"] == [{("input", "images"): f"image {index}"} for index in range(20)]
    recorded = json.loads(manifest.read_text())
    assert [item["mpk_path"] for item in recorded["outputs"]] == [f"model/{compiler.MODEL_ID}_{MIXED}_mpk.tar.gz"]
    # The vocabulary ships beside the archive under its declared name.
    assert result["runtime_files"] == [
        {"path": "model/vocabulary.npz", "sha256": hashlib.sha256(converted["vocabulary.npz"].read_bytes()).hexdigest()}
    ]
    # Fidelity compares every declared output of the quantized graph with the converted one on the five samples.
    report = json.loads((output / "fidelity.json").read_text())
    assert report["samples"] == 5 and len(record["executed"]) == 5
    assert [metric["name"] for metric in report["metrics"]] == list(load_script("surgery").OUTPUTS)
    assert all(metric["cosine_similarity"] > 0.99999 for metric in report["metrics"])
    assert report["reference"].startswith("Converted FP32") and "W8A8" in report["candidate"]


@pytest.mark.parametrize("profile_id", [BF16, W8A16])
def test_a_profile_without_int8_activations_needs_no_calibration_and_compiles_the_unmarked_graph(
    tmp_path, load_script, monkeypatch, afe_defines, prepared, profile_id
):
    compiler, helpers, quantize, converted, record, output, manifest = _compile(
        tmp_path, load_script, monkeypatch, prepared, profile_id, {"precision": profile_id}, None
    )

    (quantized,) = record["quantized"]
    assert quantized["calibration_data"] is None and quantized["graph"] == converted["model.onnx"]
    assert record["checked"] == []
    report = json.loads((output / "fidelity.json").read_text())
    assert report["build_profile_id"] == profile_id and profile_id.upper() in report["candidate"]


def test_compile_requires_a_calibration_dataset_before_writing(tmp_path, load_script, monkeypatch, prepared):
    """A calibrated profile needs --dataset, whichever of the INT8 profiles model.yaml ships."""
    compiler = load_script("compile")
    converted = _converted(tmp_path, compiler, prepared)
    parameters = {"precision": "w8a8", "calibration_samples": 20, "calibration_bins": 2048}
    monkeypatch.setattr(compiler, "component_parameters", lambda model_dir, profile, component: parameters)

    with pytest.raises(ValueError, match="requires --dataset"):
        compiler.compile_model(converted, tmp_path / "build", INT8, None, tmp_path / "fidelity")
    assert not (tmp_path / "build").exists()


def test_compiled_model_is_entirely_on_mla_with_fidelity_for_every_output(compiled: Path, load_script):
    from model_utils.compile import read_mpk_manifest

    helpers, surgery = load_script("utils.compile_helpers"), load_script("surgery")
    (archive,) = (compiled / "model").glob("*_mpk.tar.gz")
    with np.load(compiled / "model/vocabulary.npz", allow_pickle=False) as vocabulary:
        features = vocabulary["weight_0"].shape[0]

    helpers.audit_mpk(archive, surgery.INPUTS, surgery.output_shapes(features))

    manifest = read_mpk_manifest(archive)[1]
    assert [row["name"] for row in manifest["input_nodes"]] == ["images"]
    processors = [str(plugin.get("processor", "")).upper() for plugin in manifest["plugins"]]
    assert processors.count("MLA") == 1 and "A65" not in processors
    report = json.loads((compiled / "fidelity.json").read_text())
    assert report["samples"] == 5
    assert [metric["name"] for metric in report["metrics"]] == list(surgery.OUTPUTS)
