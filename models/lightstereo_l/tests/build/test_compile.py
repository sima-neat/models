from __future__ import annotations

import contextlib
import io
import json
import sys
import tarfile
import weakref
from collections import deque
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model as load_metadata
from PIL import Image

OPSET = onnx_opset_version()
ROOT = Path(__file__).resolve().parents[4]
MODEL_DIR = ROOT / "models" / "lightstereo_l"


@pytest.fixture
def scene_flow(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("scene_flow")


@pytest.fixture
def calibration(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("calibration")


def _png(value: int, size: tuple[int, int] = (960, 540)) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", size, (value, value, value)).save(stream, format="PNG")
    return stream.getvalue()


def _pfm(disparity: np.ndarray) -> bytes:
    """A little-endian one-channel PFM, which stores its rows from the bottom."""
    height, width = disparity.shape
    return f"Pf\n{width} {height}\n-1.0\n".encode() + np.flipud(disparity).astype("<f4").tobytes()


def _pair(index: int) -> tuple[str, str, str]:
    return (
        f"Monkaa/frames_finalpass/scene/left/{index:04d}.png",
        f"Monkaa/frames_finalpass/scene/right/{index:04d}.png",
        f"Monkaa/disparity/scene/left/{index:04d}.pfm",
    )


def _cal_archive(path: Path, pairs: int) -> Path:
    """The scene-flow cal layout: scene_flow/cal.txt and uniform 960x540 views, grey level = pair (+100 if right),
    each with a disparity map of the pair's index in every pixel."""
    lines, files = [], {}
    for index in range(pairs):
        left, right, disparity = _pair(index)
        lines.append(f"{left} {right} {disparity}\n")
        files.update({left: _png(index), right: _png(index + 100)})
        files[disparity] = _pfm(np.full((540, 960), index, np.float32))
    files["cal.txt"] = "".join(lines).encode()
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files.items():
            info = tarfile.TarInfo(f"scene_flow/{name}")
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return path


def test_preprocessing_takes_a_native_view_and_normalizes_it(scene_flow: ModuleType) -> None:
    result = scene_flow.preprocess_image(_png(255))

    assert result.shape == (540, 960, 3) and result.dtype == np.float32
    np.testing.assert_allclose(result[0, 0], (1 - scene_flow.MEAN) / scene_flow.STD, rtol=1e-6)
    # The graph pads the rows itself, so a view of any other size is refused rather than resized.
    with pytest.raises(ValueError, match="expected a 960x540 view"):
        scene_flow.preprocess_image(_png(0, (1242, 375)))


def test_pfm_rows_are_read_from_the_top(scene_flow: ModuleType) -> None:
    disparity = np.arange(12, dtype=np.float32).reshape(3, 4)

    np.testing.assert_array_equal(scene_flow.read_pfm(_pfm(disparity)), disparity)
    with pytest.raises(ValueError, match="one-channel"):
        scene_flow.read_pfm(b"PF\n4 3\n-1.0\n" + bytes(144))


def test_calibration_and_fidelity_take_spans_of_one_seeded_order(tmp_path: Path, calibration: ModuleType) -> None:
    dataset = _cal_archive(tmp_path / "cal.tgz", 12)

    order = calibration.selected_pairs(dataset, seed=42, offset=0, samples=12)

    # Every listed pair once, the same order for the same seed, and later spans of that order for fidelity.
    assert sorted(order) == [_pair(i) for i in range(12)]
    assert calibration.selected_pairs(dataset, seed=42, offset=4, samples=6) == order[4:10]
    with pytest.raises(ValueError, match="needs 13 pairs"):
        calibration.selected_pairs(dataset, seed=42, offset=1, samples=12)


def test_read_pairs_returns_side_by_side_frames_and_true_disparities(
    tmp_path: Path, scene_flow: ModuleType, calibration: ModuleType
) -> None:
    dataset = _cal_archive(tmp_path / "cal.tgz", 4)

    frames, disparities = calibration.read_pairs(dataset, [_pair(3), _pair(1)])

    assert frames.shape == (2, 540, 1920, 3) and disparities.shape == (2, 540, 960)
    # The fixture's grey level is the pair index for the left view and 100 more for the right one; the left
    # view fills the first 960 columns of each frame and the right view the rest.
    grey = (np.array([3, 1, 103, 101], np.float32) / 255 - scene_flow.MEAN[0]) / scene_flow.STD[0]
    np.testing.assert_allclose(frames[:, 20, 959, 0], grey[:2], rtol=1e-6)
    np.testing.assert_allclose(frames[:, 20, 960, 0], grey[2:], rtol=1e-6)
    np.testing.assert_array_equal(disparities[:, 7, 7], [3, 1])
    with pytest.raises(ValueError, match="lacks 3 listed files"):
        calibration.read_pairs(dataset, [_pair(7)])


def test_calibration_data_is_the_first_pairs_of_the_seeded_order(tmp_path: Path, calibration: ModuleType) -> None:
    dataset = _cal_archive(tmp_path / "cal.tgz", 6)

    frames = calibration.prepare_calibration_data(dataset, 2, 42)

    expected, _ = calibration.read_pairs(dataset, calibration.selected_pairs(dataset, 42, 0, 2))
    np.testing.assert_array_equal(frames, expected)


def test_end_point_error_scores_pixels_between_0_and_192(scene_flow: ModuleType) -> None:
    truth = np.array([[10.0, 20.0, 0.0], [191.0, 192.0, -3.0]], np.float32)
    disparity = np.array([[[[11.0, 18.0, 5.0], [191.0, 0.0, 9.0]]]], np.float32)

    # |11 - 10|, |18 - 20| and 0 over the three pixels between 0 and 192; the 0, 192 and -3 px pixels are not scored.
    assert scene_flow.end_point_error(disparity, truth) == pytest.approx(1.0)
    # An image with no scored pixel counts as 0, not NaN.
    assert scene_flow.end_point_error(disparity, np.full_like(truth, 300.0)) == 0.0


@pytest.fixture
def surgery(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("surgery")


def test_interface_is_one_side_by_side_frame_and_the_left_views_disparity(surgery: ModuleType) -> None:
    # The export takes both 960x540 Scene Flow views as one [left | right] frame, pads each to OpenStereo's 544x960
    # evaluation size itself, and returns the left view's disparity at the view's own size.
    assert surgery.INTERFACE == {"stereo": [1, 3, 540, 1920], "disparity": [1, 1, 540, 960]}
    assert surgery.TOP_PAD == 4
    # MAX_DISP 192 at quarter resolution: 48 cost-volume bins.
    assert surgery.BINS == 48


def _export(surgery: ModuleType, case: str) -> onnx.ModelProto:
    """The side-by-side frame sliced into its halves, summed into the disparity through a 1x1 Conv, or one fault
    validate_export must catch."""
    helper = onnx.helper
    shapes = dict(surgery.INTERFACE)
    if case == "shape":
        shapes["stereo"] = [1, 3, 544, 1920]
    inputs = [helper.make_tensor_value_info("stereo", onnx.TensorProto.FLOAT, shapes["stereo"])]
    if case == "two_inputs":
        inputs.append(helper.make_tensor_value_info("right", onnx.TensorProto.FLOAT, [1, 3, 540, 960]))
    output = helper.make_tensor_value_info("disparity", onnx.TensorProto.FLOAT, shapes["disparity"])
    constants = {
        "weight": np.ones((1, 3, 1, 1), np.float32),
        "axes": np.array([3]),
        "zero": np.array([0]),
        "half": np.array([960]),
        "end": np.array([1920]),
    }
    initializers = [onnx.numpy_helper.from_array(value, name) for name, value in constants.items()]
    nodes = [
        helper.make_node("Slice", ["stereo", "zero", "half", "axes"], ["left"]),
        helper.make_node("Slice", ["stereo", "half", "end", "axes"], ["right_view"]),
        helper.make_node("Add", ["left", "right_view"], ["sum"]),
        helper.make_node("Conv", ["sum", "weight"], ["disparity"]),
    ]
    if case == "shape_arithmetic":
        nodes.append(helper.make_node("Shape", ["sum"], ["unused"]))
    graph = helper.make_graph(nodes, "fixture", inputs, [output], initializers)
    opset = OPSET + 1 if case == "opset" else OPSET
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


@pytest.mark.parametrize("case", ["valid", "opset", "two_inputs", "shape", "shape_arithmetic"])
def test_export_must_keep_the_stereo_interface_without_index_arithmetic(
    tmp_path: Path, case: str, surgery: ModuleType
) -> None:
    from model_utils.onnx_graph import validate_export

    path = tmp_path / "model.onnx"
    onnx.save(_export(surgery, case), path)
    inputs = {surgery.INPUT: surgery.INTERFACE[surgery.INPUT]}
    outputs = {surgery.OUTPUT: surgery.INTERFACE[surgery.OUTPUT]}

    if case == "valid":
        validate_export(path, inputs, outputs, forbidden_ops=surgery.FORBIDDEN_OPS)
    else:
        with pytest.raises(ValueError):
            validate_export(path, inputs, outputs, forbidden_ops=surgery.FORBIDDEN_OPS)


def _upstream_readout(prob: Any, weights: Any) -> Any:
    """OpenStereo regresses the disparity, unfolds its 3x3 neighbourhoods and blends them at full resolution."""
    import torch
    from torch.nn import functional

    disparity = (prob * torch.arange(48.0).view(1, 48, 1, 1)).sum(1, keepdim=True) * 4
    neighbours = functional.unfold(disparity, 3, padding=1).reshape(1, 9, *disparity.shape[2:])
    return (functional.interpolate(neighbours, scale_factor=4, mode="nearest") * weights).sum(1, keepdim=True)


def test_centred_readout_equals_upstreams_unfold_readout(surgery: ModuleType) -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(0)
    prob = torch.randn(1, 48, 6, 7, generator=generator).mul(3).softmax(1)
    weights = torch.randn(1, 9, 24, 28, generator=generator).softmax(1)

    disparity = surgery.centred_readout(prob, weights)

    # Every pixel is compared, so the zeros unfold pads the border with count too.
    np.testing.assert_allclose(disparity.numpy(), _upstream_readout(prob, weights).numpy(), atol=2e-4)


def test_centred_readout_cancels_a_scale_error_of_the_probabilities(surgery: ModuleType) -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(0)
    prob = torch.randn(1, 48, 6, 7, generator=generator).softmax(1)
    weights = torch.randn(1, 9, 24, 28, generator=generator).softmax(1)

    relative_error = (surgery.centred_readout(prob * 1.004, weights) / _upstream_readout(prob, weights) - 1).abs()

    # Only the square of the 0.4% scale error remains, border pixels included.
    assert relative_error.max() < 5e-5


def test_centred_readout_ignores_a_scale_error_of_the_blending_weights(surgery: ModuleType) -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(0)
    # Every pixel has the same bin probabilities, so the disparity is constant.
    prob = torch.randn(1, 48, 1, 1, generator=generator).softmax(1).expand(1, 48, 6, 7)
    weights = torch.randn(1, 9, 24, 28, generator=generator).softmax(1)

    relative_error = (surgery.centred_readout(prob, weights * 1.004) / _upstream_readout(prob, weights) - 1).abs()

    # Blending the disparities themselves would move every pixel by 0.4%. The border also blends the zeros around the
    # image, so only the interior is compared.
    assert relative_error[:, :, 4:-4, 4:-4].max() < 1e-5


def test_centred_readout_recovers_what_rounding_takes_from_the_coarse_disparity(
    surgery: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(0)
    # Disparities within a few pixels of 50, where BF16 numbers are 0.25 px apart.
    centres = 12.5 + 0.2 * torch.randn(1, 1, 6, 7, generator=generator)
    prob = (-((torch.arange(48.0).view(1, 48, 1, 1) - centres) ** 2)).softmax(1)
    weights = torch.randn(1, 9, 24, 28, generator=generator).softmax(1)
    convolve = torch.nn.functional.conv2d

    def rounded_regression(value: Any, kernel: Any, bias: Any = None, **options: Any) -> Any:
        """Round the result of the coarse regression, the only convolution of the 48 bins without a bias, to BF16's 8
        significant bits."""
        result = convolve(value, kernel, bias, **options)
        if kernel.shape[1] != 48 or bias is not None:
            return result

        mantissa, exponent = torch.frexp(result)
        return torch.ldexp(torch.round(mantissa * 256) / 256, exponent)

    monkeypatch.setattr(torch.nn.functional, "conv2d", rounded_regression)
    error = (surgery.centred_readout(prob, weights) - _upstream_readout(prob, weights)).abs()

    # Rounding alone would leave errors of up to half a step, 0.125 px.
    assert error.max() < 0.001


# The export's node names, for the left view and then the right one.
STEM_OPERATIONS = [
    "/network/" + name.format(view=view)
    for view in ("", "_1")
    for name in (
        "backbone/conv_stem{view}/Conv",
        "backbone{view}/Clip",
        "backbone/block0/block0.0/conv_dw{view}/Conv",
        "backbone/block0/block0.0{view}/Clip",
        "backbone/block0/block0.0/conv_pw{view}/Conv",
        "backbone/block1/block1.0/conv_pw{view}/Conv",
        "backbone/block1/block1.0{view}/Clip",
        "backbone/block1/block1.0/conv_dw{view}/Conv",
        "backbone/block1/block1.0{view}/Clip_1",
        "backbone/block1/block1.0/conv_pwl{view}/Conv",
    )
]
# The next block, whose convolution and Add read the stem.
BLOCK1_OPERATIONS = [
    "/network/backbone/block1/" + name.format(view=view)
    for view in ("", "_1")
    for name in ("block1.1/conv_pw{view}/Conv", "block1.1{view}/Clip", "block1.1{view}/Add")
]
TAIL_OPERATIONS = [
    f"/network/cost_agg/{name}"
    for name in (
        "conv6/conv6.0/ConvTranspose",
        "conv6/conv6.1/BatchNormalization",
        "redir1/pwconv/pwconv.0/Conv",
        "redir1/pwconv/pwconv.2/Clip",
        "redir1/dwconv/dwconv.0/Conv",
        "redir1/dwconv/dwconv.2/Clip",
        "redir1/pwliner/pwliner.0/Conv",
        "redir1/Add",
        "Add_1",
        "Relu_1",
    )
]
READOUT_OPERATIONS = ["bins", "regression", "weights", "product", "total"]


def _mixed_export(path: Path) -> Path:
    """The backbone stem and next block of both views, their sum, the cost aggregation's tail, then the read-out's
    shape: a softmax regressed by a convolution, times a second softmax, added to the regression."""
    helper = onnx.helper
    nodes = []

    def chain(value: str, names: list[str]) -> str:
        """Append convolutions and Clips that each read the one before, and return the last one's result."""
        for name in names:
            operator, inputs = ("Clip", [value]) if "/Clip" in name else ("Conv", [value, "kernel"])
            nodes.append(helper.make_node(operator, inputs, [name], name=name))
            value = name
        return value

    for stem, (conv, clip, add) in (
        (STEM_OPERATIONS[:10], BLOCK1_OPERATIONS[:3]),
        (STEM_OPERATIONS[10:], BLOCK1_OPERATIONS[3:]),
    ):
        stem_result = chain("stereo", stem)
        nodes.append(helper.make_node("Add", [stem_result, chain(stem_result, [conv, clip])], [add], name=add))
    nodes.append(helper.make_node("Add", [BLOCK1_OPERATIONS[2], BLOCK1_OPERATIONS[5]], ["features"], name="features"))

    upsample, normalize, *skip, skip_add, add, relu = TAIL_OPERATIONS
    statistics = ["ones", "zeros", "zeros", "ones"]
    nodes += [
        helper.make_node("ConvTranspose", ["features", "kernel"], [upsample], name=upsample),
        helper.make_node("BatchNormalization", [upsample, *statistics], [normalize], name=normalize),
    ]
    nodes += [
        helper.make_node("Add", ["features", chain("features", skip)], [skip_add], name=skip_add),
        helper.make_node("Add", [normalize, skip_add], [add], name=add),
        helper.make_node("Relu", [add], [relu], name=relu),
        helper.make_node("Softmax", [relu], ["bins"], name="bins"),
        helper.make_node("Conv", ["bins", "kernel"], ["regressed"], name="regression"),
        helper.make_node("Softmax", ["features"], ["blend"], name="weights"),
        helper.make_node("Mul", ["regressed", "blend"], ["correction"], name="product"),
        helper.make_node("Add", ["regressed", "correction"], ["disparity"], name="total"),
    ]
    values = [
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 1, 2, 2]) for name in ("stereo", "disparity")
    ]
    constants = {
        "kernel": np.ones((1, 1, 1, 1), np.float32),
        "ones": np.ones(1, np.float32),
        "zeros": np.zeros(1, np.float32),
    }
    initializers = [onnx.numpy_helper.from_array(value, name) for name, value in constants.items()]
    onnx.save(helper.make_model(helper.make_graph(nodes, "fixture", values[:1], values[1:], initializers)), path)
    return path


@pytest.fixture
def quantize(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("quantize")


def test_each_fused_group_is_marked_once_bf16_in_the_regions_and_int8_after_them(
    tmp_path: Path, quantize: ModuleType
) -> None:
    source = onnx.load(_mixed_export(tmp_path / "model.onnx"))
    unmarked = source.SerializeToString()

    marked = quantize.apply_mixed_precision(source, "w8a8_mixed")

    producers = {value: node.name for node in marked.graph.node for value in node.output}
    marks = [node for node in marked.graph.node if node.op_type == "AnnotatePrecision"]
    precisions = {producers[node.input[0]]: onnx.helper.get_node_attr_value(node, "precision") for node in marks}
    # Only the last operation of each fused group is marked, so a convolution or addition followed by its activation is
    # not, and neither are the operations between the regions. The transposed convolution and its batch normalization
    # do not fuse, so both are.
    bf16 = [STEM_OPERATIONS[view + index] for view in (0, 10) for index in (1, 3, 4, 6, 8, 9)]
    bf16 += [TAIL_OPERATIONS[index] for index in (0, 1, 3, 5, 6, 7, 9)]
    int8 = [BLOCK1_OPERATIONS[index] for index in (1, 2, 4, 5)]
    assert precisions == dict.fromkeys(bf16 + READOUT_OPERATIONS, b"bfloat16") | dict.fromkeys(int8, b"int8")
    assert len(marks) == len(precisions)
    # Each mark keeps its operation's value name, so the graph still returns "disparity".
    assert "disparity" in producers and [output.name for output in marked.graph.output] == ["disparity"]
    assert {node.domain for node in marks} == {"ai.sima"}
    assert ("ai.sima", 1) in {(item.domain, item.version) for item in marked.opset_import}
    # The source stays unmarked: numerical fidelity runs it in ONNX Runtime.
    assert source.SerializeToString() == unmarked


@pytest.mark.parametrize(
    ("conv", "clip", "other_reader", "marked"),
    [
        pytest.param("bfloat16", "bfloat16", None, {"clip": "bfloat16"}, id="same_precision"),
        pytest.param("int8", None, None, {"clip": "int8"}, id="unmarked_activation"),
        pytest.param("bfloat16", "int8", None, {"conv": "bfloat16", "clip": "int8"}, id="bf16_before_int8"),
        pytest.param("int8", "bfloat16", None, {"conv": "int8", "clip": "bfloat16"}, id="int8_before_bf16"),
        pytest.param("int8", None, "operation", {"conv": "int8"}, id="second_reader"),
        pytest.param("int8", None, "graph output", {"conv": "int8"}, id="graph_output"),
    ],
)
def test_a_mark_moves_only_to_a_sole_activation_without_the_other_precision(
    conv: str, clip: str | None, other_reader: str | None, marked: dict[str, str], quantize: ModuleType
) -> None:
    helper = onnx.helper
    nodes = [
        helper.make_node("Conv", ["image", "kernel"], ["features"], name="conv"),
        helper.make_node("Clip", ["features"], ["clipped"], name="clip"),
    ]
    outputs = ["clipped"]
    if other_reader == "operation":
        nodes.append(helper.make_node("Neg", ["features"], ["negated"], name="other"))
    elif other_reader == "graph output":
        outputs.append("features")
    values = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None) for name in outputs]
    model = helper.make_model(helper.make_graph(nodes, "fixture", [], values))
    marks = {"conv": conv} if clip is None else {"conv": conv, "clip": clip}

    assert quantize.fused_group_marks(model, marks) == marked


@pytest.mark.parametrize(
    ("fault", "error"),
    [("renamed_view", "each of the 2 views"), ("other_activation", "to feed one Clip")],
)
def test_a_graph_without_the_backbone_stem_is_refused(
    fault: str, error: str, tmp_path: Path, quantize: ModuleType
) -> None:
    source = onnx.load(_mixed_export(tmp_path / "model.onnx"))
    nodes = {node.name: node for node in source.graph.node}
    if fault == "renamed_view":
        nodes[STEM_OPERATIONS[10]].name = "/network/encoder/Conv"
    else:
        nodes[STEM_OPERATIONS[1]].op_type = "Relu"

    with pytest.raises(ValueError, match=error):
        quantize.stem_operations(source)


def test_a_profile_without_regions_compiles_the_source_unmarked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quantize: ModuleType
) -> None:
    source = onnx.load(_mixed_export(tmp_path / "model.onnx"))
    monkeypatch.setattr(
        quantize, "component_parameters", lambda model_dir, profile_id, component_id: {"precision": "w16a16"}
    )

    assert quantize.apply_mixed_precision(source, "w16a16") is source


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("conv6", "found no /cost_agg/conv6/ operation"),
        ("redir1", "found no /cost_agg/redir1/ operation"),
        ("second_softmax", "end at one read-out softmax, found .*bins.*weights"),
        ("graph_output", "end at one read-out softmax, found .*bins.*graph output"),
    ],
)
def test_a_graph_without_the_aggregation_tail_before_one_softmax_is_refused(
    fault: str, error: str, tmp_path: Path, quantize: ModuleType
) -> None:
    source = onnx.load(_mixed_export(tmp_path / "model.onnx"))
    if fault == "second_softmax":
        next(node for node in source.graph.node if node.name == "weights").input[0] = TAIL_OPERATIONS[-1]
    elif fault == "graph_output":
        source.graph.output.add().name = TAIL_OPERATIONS[-1]
    else:
        for node in source.graph.node:
            node.name = node.name.replace(f"/{fault}/", "/renamed/")

    with pytest.raises(ValueError, match=error):
        quantize.tail_operations(source)


def test_a_graph_without_both_readout_softmaxes_is_refused(tmp_path: Path, quantize: ModuleType) -> None:
    source = onnx.load(_mixed_export(tmp_path / "model.onnx"))
    next(node for node in source.graph.node if node.name == "weights").op_type = "Relu"

    with pytest.raises(ValueError, match="the read-out's 2 softmaxes"):
        quantize.readout_operations(source)


@pytest.mark.parametrize(
    ("build_id", "parameters", "error"),
    [
        ("w8a8_mixed", {"precision": "w8a8", "bf16_regions": ["readout"]}, None),
        ("w16a16", {"precision": "w16a16"}, None),
        ("w8a8", {"precision": "w8a8", "bf16_regions": ["readout"]}, "mixed token"),
        ("w8a8_mixed", {"precision": "w8a8"}, "mixed token"),
        ("w16a16_mixed", {"precision": "w16a16", "bf16_regions": ["readout"]}, "W8A8 build"),
        ("w8a8_mixed", {"precision": "w8a8", "bf16_regions": ["readout", "readout"]}, "distinct regions"),
        ("w8a8_mixed", {"precision": "w8a8", "bf16_regions": ["backbone"]}, "unknown BF16 regions"),
        # INT8 weights would about halve the disparity.
        ("w8a8", {"precision": "w8a8"}, "must be w16a16 or list readout"),
        ("w8a8_mixed", {"precision": "w8a8", "bf16_regions": ["backbone_stem"]}, "must be w16a16 or list readout"),
    ],
)
def test_bf16_regions_belong_to_a_w8a8_profile_named_mixed(
    build_id: str, parameters: dict, error: str | None, quantize: ModuleType
) -> None:
    if error is None:
        assert quantize._bf16_regions(build_id, parameters) == parameters.get("bf16_regions", [])
    else:
        with pytest.raises(ValueError, match=error):
            quantize._bf16_regions(build_id, parameters)


class _Precision(Enum):
    # The Model Compiler's QuantizationPrecision values, for checks that run without it.
    INT_8 = "int8"
    BFLOAT_16 = "bfloat16"


def _quantized(int8: list[str], unnamed: list[str]) -> SimpleNamespace:
    """The quantized fixture graph, each operation naming the ONNX operations it came from. The operations in int8 run
    INT8 and the rest BF16. Those in unnamed lost their source names."""
    # The compiler fuses an operation with the activation after it at the same precision.
    fused: dict[str, list[str]] = {}
    first = ""
    for name in [*STEM_OPERATIONS, *BLOCK1_OPERATIONS, "features", *TAIL_OPERATIONS, *READOUT_OPERATIONS]:
        fusible = name.endswith(("/Clip", "/Clip_1", "/Relu_1"))
        if fusible and (name in int8) == (first in int8):
            fused[first].append(name)
        else:
            first = name
            fused[first] = [name]

    def node(operator: str, precision: object, sources: list[str] | None) -> SimpleNamespace:
        config = SimpleNamespace(quantization_precision=SimpleNamespace(value=precision))
        operation = type(operator, (), {})()
        return SimpleNamespace(source_node_names=sources, ir=SimpleNamespace(operation=operation, quant_config=config))

    nodes = [
        node(
            {"bins": "SoftmaxOp", "weights": "SoftmaxOp"}.get(name, "OtherOp"),
            _Precision.INT_8 if name in int8 else _Precision.BFLOAT_16,
            None if name in unnamed else sources,
        )
        for name, sources in fused.items()
    ]
    # One operation fused from both sides of the stem's boundary may take either precision, and does not show that the
    # stem kept BF16.
    nodes.append(node("FusedOp", _Precision.BFLOAT_16, [STEM_OPERATIONS[-1], BLOCK1_OPERATIONS[3]]))
    # A layout operation has no precision of its own, and a segment no quantization configuration.
    nodes += [node("ReshapeOp", None, ["bins"]), SimpleNamespace(ir=SimpleNamespace(operation=object()))]
    return SimpleNamespace(_net=SimpleNamespace(iter_nodes_recursive=lambda: nodes))


INT8_OPERATIONS = [*BLOCK1_OPERATIONS, "features"]


@pytest.mark.parametrize(
    ("int8", "unnamed", "errors"),
    [
        pytest.param(INT8_OPERATIONS, [], [], id="every_mark_kept"),
        pytest.param([*INT8_OPERATIONS, "total"], [], ["['total']: int8"], id="final_mark_ignored"),
        # As many convolutions run BF16 as the marks ask for, but not the marked ones.
        pytest.param(
            [STEM_OPERATIONS[0], *BLOCK1_OPERATIONS[3:], "features"],
            [],
            [f"'{STEM_OPERATIONS[0]}']: int8", f"'{BLOCK1_OPERATIONS[0]}']: bfloat16"],
            id="stem_lost_and_another_convolution_bf16",
        ),
        pytest.param(["features"], [], [f"'{name}'" for name in BLOCK1_OPERATIONS], id="bf16_past_the_stem"),
        # The addition carries no mark of its own: the activation it should have fused with holds it.
        pytest.param(
            [*INT8_OPERATIONS, TAIL_OPERATIONS[8]], [], [f"['{TAIL_OPERATIONS[8]}']: int8"], id="group_not_fused"
        ),
        pytest.param(INT8_OPERATIONS, STEM_OPERATIONS, ["['backbone_stem'] kept BF16"], id="stem_names_missing"),
        pytest.param(INT8_OPERATIONS, READOUT_OPERATIONS, ["['readout'] kept BF16"], id="readout_names_missing"),
        pytest.param(
            [*INT8_OPERATIONS, "bins"], ["bins"], ["expected 2 BF16 softmaxes, found 1"], id="int8_softmax_without_name"
        ),
    ],
)
def test_mixed_build_fails_unless_each_operation_runs_at_its_marked_precision(
    int8: list[str],
    unnamed: list[str],
    errors: list[str],
    tmp_path: Path,
    quantize: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "afe.core.configs", SimpleNamespace(QuantizationPrecision=_Precision))
    source = onnx.load(_mixed_export(tmp_path / "model.onnx"))
    quantized = _quantized(int8, unnamed)
    regions = ["readout", "aggregation_tail", "backbone_stem"]

    if not errors:
        quantize.require_mixed_precision(quantized, source, regions)
    else:
        with pytest.raises(RuntimeError) as failure:
            quantize.require_mixed_precision(quantized, source, regions)
        # One error names every operation off its mark.
        assert all(error in str(failure.value) for error in errors)


def _mpk_manifest(compile_module: ModuleType) -> dict:
    """A plugin chain of the compiled MPK: a cast of the frame, the MLA, then a slice and a cast back."""
    return {
        "input_nodes": [{"name": "stereo", "size": 1 * 3 * 540 * 1920 * 4}],
        "plugins": [
            {"sequence": 1, "processor": "EV74", "config_params": {"kernel": "cast_transform"}},
            {"sequence": 2, "processor": "MLA", "config_params": {}},
            {"sequence": 3, "processor": "EV74", "config_params": {"kernel": "slice_transform"}},
            {
                "sequence": 4,
                "processor": "EV74",
                "config_params": {"kernel": "cast_transform"},
                "output_nodes": [{"size": 1 * 1 * 540 * 960 * 4}],
            },
        ],
    }


def _write_mpk(path: Path, manifest: dict) -> None:
    with tarfile.open(path, "w:gz") as stream:
        for name, content in (("model.elf", b"elf"), ("model_mpk.json", json.dumps(manifest).encode())):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            stream.addfile(info, io.BytesIO(content))


@pytest.mark.parametrize("case", ["valid", "two_inputs", "output", "two_mla", "host", "cpu_host"])
def test_mpk_audit_requires_one_mla_segment_and_the_stereo_interface(
    tmp_path: Path, case: str, load_script: Callable[[str], ModuleType]
) -> None:
    compile_module = load_script("compile")
    manifest = _mpk_manifest(compile_module)
    plugins = manifest["plugins"]
    if case == "two_inputs":
        manifest["input_nodes"].append({"name": "right", "size": 1 * 3 * 540 * 960 * 4})
    elif case == "output":
        plugins[-1]["output_nodes"][0]["size"] = 1 * 1 * 544 * 960 * 4
    elif case == "two_mla":
        plugins.insert(2, {"sequence": 2, "processor": "MLA", "config_params": {}})
    elif case == "host":
        plugins.insert(2, {"sequence": 2, "processor": "A65", "config_params": {}})
    elif case == "cpu_host":
        plugins.insert(2, {"sequence": 2, "processor": "CPU", "config_params": {}})
    archive = tmp_path / "model_mpk.tar.gz"
    _write_mpk(archive, manifest)

    if case == "valid":
        compile_module.audit_mpk(archive)
    else:
        with pytest.raises(RuntimeError):
            compile_module.audit_mpk(archive)


def test_fidelity_compares_the_quantized_disparity_with_the_onnx_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    load_script: Callable[[str], ModuleType],
) -> None:
    compile_module = load_script("compile")
    fidelity = load_metadata(MODEL_DIR)["numerical_fidelity"]
    pairs = [("a/left.png", "a/right.png", "a/disparity.pfm"), ("b/left.png", "b/right.png", "b/disparity.pfm")]
    # Two side-by-side frames of 2x2 views, valued 1 and 2, whose left views' true disparity is 4 px everywhere.
    frames = np.stack([np.full((2, 4, 3), value, np.float32) for value in (1.0, 2.0)])
    truths = np.full((2, 2, 2), 4.0, np.float32)
    onnx_inputs = []

    class Session:
        def __init__(self, path: str, providers: list[str]) -> None:
            pass

        def run(self, outputs: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            onnx_inputs.append(feeds["stereo"].shape)
            return [np.full((1, 1, 2, 2), feeds["stereo"][0, 0, 0, 0], np.float32)]

    def execute(inputs: dict, use_jax: bool) -> list[np.ndarray]:
        # The quantized graph returns the disparity channels-last, with its last pixel 1 px above the ONNX's.
        (frame,) = inputs.values()
        disparity = np.full((1, 2, 2, 1), frame[0, 0, 0, 0], np.float32)
        disparity[0, 1, 1, 0] += 1
        return [disparity]

    monkeypatch.setattr(compile_module, "selected_pairs", lambda dataset, seed, offset, samples: pairs)
    monkeypatch.setattr(compile_module, "read_pairs", lambda dataset, selected: (frames, truths))
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=Session))

    report = compile_module.measure_fidelity(
        tmp_path / "model.onnx", SimpleNamespace(execute=execute), tmp_path / "cal.tgz", fidelity, "w8a8_mixed"
    )

    assert onnx_inputs == [(1, 3, 2, 4)] * 2
    assert (report["model_id"], report["build_profile_id"], report["samples"]) == ("lightstereo_l", "w8a8_mixed", 2)
    (metric,) = report["metrics"]
    assert metric["name"] == "disparity"
    assert metric["max_absolute_error"] == 1.0
    assert metric["mean_absolute_error"] == 0.25
    # Each pair's EPE against the true 4 px: 3 and 2 px for the ONNX, 2.75 and 1.75 px for the quantized graph.
    assert "Scene Flow EPE on the 2 fidelity pairs: 2.500 px ONNX, 2.250 px quantized (-10.0%)" in caplog.text


def test_compile_requires_the_calibration_dataset(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model.onnx"
    model.touch()
    profile = "w8a8_mixed"
    argv = [
        "compile.py",
        "--model",
        str(model),
        "--output-dir",
        str(tmp_path / "out"),
        "--build-profile",
        profile,
        "--compile-invocation",
        profile,
        "--fidelity-dataset",
        str(tmp_path),
    ]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(ValueError, match="--dataset"):
        load_script("compile").main()


def test_compile_reads_the_declared_build_parameters(load_script: Callable[[str], ModuleType]) -> None:
    compile_module = load_script("compile")
    model_dir, component_id = compile_module.MODEL_DIR, compile_module.COMPONENT_ID

    assert compile_module.component_parameters(model_dir, "w8a8_mixed", component_id) == {
        "precision": "w8a8",
        "calibration_bins": 2048,
        "calibration_samples": 16,
        "bf16_regions": ["readout", "aggregation_tail", "backbone_stem"],
    }


@pytest.mark.parametrize(
    ("precision", "activations", "weights"),
    [("w8a8", "quantization_scheme", "quantization_scheme"), ("w16a16", "bfloat16_scheme", "bfloat16_scheme")],
)
def test_every_precision_calibrates_its_histogram_ranges(
    precision: str,
    activations: str,
    weights: str,
    monkeypatch: pytest.MonkeyPatch,
    quantize: ModuleType,
) -> None:
    defines = MagicMock()
    monkeypatch.setitem(sys.modules, "afe.apis.defines", defines)

    quantize.quantization_config({"precision": precision, "calibration_bins": 2048})

    # The instance normalizations' square roots run as INT8 lookup tables even with BF16 activations, so each
    # precision takes its ranges from the calibration pairs rather than skipping calibration.
    defines.HistogramMSEMethod.assert_called_once_with(2048)
    params = defines.QuantizationParams.call_args.kwargs
    assert params["calibration_method"] is defines.HistogramMSEMethod.return_value
    assert params["activation_quantization_scheme"] is getattr(defines, activations).return_value
    assert params["weight_quantization_scheme"] is getattr(defines, weights).return_value


def test_an_unsupported_precision_fails_before_reading_calibration_bins(
    monkeypatch: pytest.MonkeyPatch, quantize: ModuleType
) -> None:
    # A precision this recipe does not configure must name itself, not fail on calibration_bins it never declares.
    monkeypatch.setitem(sys.modules, "afe.apis.defines", MagicMock())

    with pytest.raises(ValueError, match="unsupported precision: w4a16"):
        quantize.quantization_config({"precision": "w4a16"})


def test_the_declared_precision_still_requires_calibration_bins(
    monkeypatch: pytest.MonkeyPatch, quantize: ModuleType
) -> None:
    monkeypatch.setitem(sys.modules, "afe.apis.defines", MagicMock())
    with pytest.raises(KeyError, match="calibration_bins"):
        quantize.quantization_config({"precision": "w8a8"})


def _declared_profiles() -> list[str]:
    return [profile["id"] for profile in load_metadata(MODEL_DIR)["build_profiles"]]


@pytest.fixture
def afe_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> SimpleNamespace:
    """compile.py with AFE stand-ins that record each step, on the mixed fixture graph."""
    compile_module = load_script("compile")
    events: list[str] = []
    build = SimpleNamespace(
        compile=compile_module, events=events, source=_mixed_export(tmp_path / "model.onnx"), calibration=[]
    )

    def prepare_calibration_data(dataset: Path, count: int, seed: int) -> str:
        build.calibration.append((dataset, count, seed))
        return "frames"

    def compile_mpk(output_path: str, log_level: int) -> None:
        events.append("compile")
        Path(output_path).mkdir(parents=True)
        (Path(output_path) / "model_mpk.tar.gz").write_bytes(b"mpk")

    def quantize(**kwargs: Any) -> MagicMock:
        events.append("quantize")
        return build.quantized

    def require_mixed_precision(quantized: Any, model: onnx.ModelProto, regions: list[str]) -> None:
        events.append("bf16 check")
        build.checked = (model, regions)

    def measure_fidelity(source: Path, candidate: Any, dataset: Path, config: dict, profile_id: str) -> dict:
        events.append("fidelity")
        build.fidelity_source = source
        return {"metrics": [{"name": "disparity"}]}

    build.quantized = MagicMock()
    build.quantized.compile.side_effect = compile_mpk
    build.load_model = MagicMock()
    build.load_model.return_value.quantize.side_effect = quantize
    build.onnx_source = MagicMock()
    monkeypatch.setattr(compile_module, "prepare_calibration_data", prepare_calibration_data)
    monkeypatch.setattr(compile_module, "InputName", str)
    monkeypatch.setattr(compile_module, "DataGenerator", dict)
    monkeypatch.setattr(compile_module, "convert_data_generator_to_iterable", lambda generator: generator)
    monkeypatch.setattr(compile_module, "load_model", build.load_model)
    monkeypatch.setattr(compile_module, "onnx_source", build.onnx_source)
    monkeypatch.setattr(compile_module, "measure_fidelity", measure_fidelity)
    monkeypatch.setattr(compile_module, "require_mixed_precision", require_mixed_precision)
    build.audit_mpk = compile_module.audit_mpk
    monkeypatch.setattr(compile_module, "audit_mpk", lambda archive: events.append(f"audit {archive.name}"))
    return build


@pytest.mark.parametrize("profile_id", _declared_profiles())
def test_compile_measures_fidelity_on_the_unmarked_graph_before_the_mla_compile(
    tmp_path: Path, afe_build: SimpleNamespace, profile_id: str
) -> None:
    recipe = afe_build.compile
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)
    mixed = "bf16_regions" in parameters
    output_dir = tmp_path / "out"

    archive = recipe.compile_model(afe_build.source, output_dir, profile_id, tmp_path / "cal.tgz", tmp_path / "fid")

    seed = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]["seed"]
    assert afe_build.calibration == [(tmp_path / "cal.tgz", parameters["calibration_samples"], seed)]
    # A mixed build compiles a marked copy; fidelity always runs the unmarked source, before the MLA compile.
    (graph,), importer = afe_build.onnx_source.call_args
    assert (Path(graph).name == "model-bf16-regions.onnx") is mixed and (graph == str(afe_build.source)) is not mixed
    assert importer == {"shape_dict": {"stereo": (1, 3, 540, 1920)}, "layout": "NCHW", "flexible_batch_size": True}
    assert afe_build.fidelity_source == afe_build.source
    assert afe_build.events == [
        "quantize",
        *(["bf16 check"] if mixed else []),
        "fidelity",
        "compile",
        "audit model_mpk.tar.gz",
    ]
    if mixed:
        # The precision check finds the regions in the unmarked graph.
        assert afe_build.checked == (onnx.load(afe_build.source), parameters["bf16_regions"])
    quantize = afe_build.load_model.return_value.quantize.call_args.kwargs
    assert quantize["calibration_data"] == {"stereo": "frames"}
    assert quantize["model_name"] == f"{MODEL_DIR.name}_{profile_id}"
    assert set(afe_build.quantized.compile.call_args.kwargs) == {"output_path", "log_level"}
    assert archive == output_dir / "model" / "model_mpk.tar.gz" and archive.read_bytes() == b"mpk"
    assert json.loads((output_dir / "fidelity.json").read_text(encoding="utf-8")) == {
        "metrics": [{"name": "disparity"}]
    }


@pytest.mark.parametrize("stage", ["quantize", "compile"])
def test_a_compiler_system_exit_fails_the_build(tmp_path: Path, afe_build: SimpleNamespace, stage: str) -> None:
    failing = afe_build.load_model.return_value.quantize if stage == "quantize" else afe_build.quantized.compile
    failing.side_effect = SystemExit(0)
    profile_id = _declared_profiles()[0]

    with pytest.raises(RuntimeError, match=f"failed to {stage}"):
        afe_build.compile.compile_model(afe_build.source, tmp_path / "out", profile_id, tmp_path, tmp_path)
    assert not (tmp_path / "out" / "model").exists()


def test_a_corrupted_mpk_fails_its_audit_before_it_is_copied(
    tmp_path: Path, afe_build: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The stand-in compiler writes bytes that are not a gzip archive.
    monkeypatch.setattr(afe_build.compile, "audit_mpk", afe_build.audit_mpk)

    with pytest.raises(tarfile.ReadError):
        afe_build.compile.compile_model(
            afe_build.source, tmp_path / "out", _declared_profiles()[0], tmp_path / "cal.tgz", tmp_path / "fid"
        )
    assert not (tmp_path / "out" / "model").exists()


def test_model_calibrates_every_profile_and_compares_disparity_on_scene_flow() -> None:
    model = load_metadata(MODEL_DIR)
    assert model["components"][0]["interface"]["format"] == "onnx"
    assert [profile["id"] for profile in model["build_profiles"]] == ["w8a8_mixed"]
    assert {profile["components"][0]["calibration"] for profile in model["build_profiles"]} == {"scene-flow-cal"}
    largest = max(profile["components"][0]["parameters"]["calibration_samples"] for profile in model["build_profiles"])
    fidelity = model["numerical_fidelity"]
    # Calibration takes the first pairs of the seeded order, so the fidelity pairs must start after them.
    assert fidelity["selection"]["offset"] >= largest
    assert fidelity["dataset"]["variant"] == "cal" and fidelity["outputs"] == ["disparity"]


def test_compiled_build_holds_the_audited_mpk_and_a_disparity_fidelity_report(
    compiled: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    (archive,) = (compiled / "model").glob("*_mpk.tar.gz")
    load_script("compile").audit_mpk(archive)
    report = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))
    (metric,) = report["metrics"]
    assert metric["name"] == "disparity"
    assert np.isfinite([metric["mean_absolute_error"], metric["cosine_similarity"]]).all()


# The accuracy stage is disabled, so keep its host checks in an enabled stage.

LIGHTSTEREO_ID = "lightstereo_l"
VIEW = (540, 960)


def test_d1_all_counts_errors_over_both_3_px_and_5_percent(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    truth = np.array([[100.0, 100.0, 40.0, 40.0, 191.0, 0.0, -3.0, 192.0]], np.float32)
    disparity = truth + np.array([[-4.8, 6.0, 3.0, 3.5, 20.0, 9.0, 9.0, 20.0]], np.float32)

    # Of the five pixels between 0 and 192, 6 px off 100, 3.5 px off 40 and 20 px off 191 exceed both bounds; 4.8 px
    # under 100 is not over 5% of 100, and 3 px off 40 is not over 3 px. The 0, -3 and 192 px pixels are not counted,
    # though 20 px off 192 would exceed both bounds too.
    assert accuracy.d1_all(disparity, truth) == pytest.approx(60.0)
    # A pair with no counted pixel scores 0, not NaN.
    assert accuracy.d1_all(disparity, np.zeros_like(truth)) == 0.0


def _view_png(path: Path, value: int | np.ndarray) -> None:
    # Imported here because the DevKit's test environment has no Pillow, and the stage tests below need none.
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.full((*VIEW, 3), value, np.uint8) if np.isscalar(value) else value
    Image.fromarray(pixels).save(path)


def _disparity_pfm(path: Path, disparity: np.ndarray) -> None:
    """A little-endian one-channel PFM, which stores its rows from the bottom."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"Pf\n960 540\n-1.0\n" + np.flipud(disparity).astype("<f4").tobytes())


def _test_list(dataset: Path, test_list: str) -> list[np.ndarray]:
    """Three listed test pairs of uniform grey views, and their true disparities. The first truth counts only 10
    pixels; the other two count every pixel."""
    sparse = np.zeros(VIEW, np.float32)
    sparse[:2, :5] = 50.0
    dense = np.full(VIEW, 50.0, np.float32)
    lines = []
    for index, (left, right, truth) in enumerate([(60, 90, sparse), (30, 120, dense), (150, 210, dense)]):
        views = [f"FlyingThings3D/frames_finalpass/TEST/A/000{index}/{view}/0006.png" for view in ("left", "right")]
        disparity = f"FlyingThings3D/disparity/TEST/A/000{index}/left/0006.pfm"
        _view_png(dataset / views[0], left)
        _view_png(dataset / views[1], right)
        _disparity_pfm(dataset / disparity, truth)
        lines.append(f"{views[0]} {views[1]} {disparity}\n")
    (dataset / test_list).write_text("".join(lines), encoding="utf-8")
    return [sparse, dense, dense]


def _textured_pairs(dataset: Path, count: int) -> list[tuple[str, str, str]]:
    """count listed pairs of distinct textured views, each with a dense true disparity of 50 px."""
    rows, columns = np.indices(VIEW)
    pairs = []
    for index in range(count):
        names = tuple(f"pair{index}/{name}" for name in ("left.png", "right.png", "disparity.pfm"))
        for offset, name in enumerate(names[:2]):
            channels = [rows * 7 + index * 31, columns * 3 + offset * 17, rows + columns + index]
            _view_png(dataset / name, (np.stack(channels, axis=-1) % 256).astype(np.uint8))
        _disparity_pfm(dataset / names[2], np.full(VIEW, 50.0, np.float32))
        pairs.append(names)
    (dataset / "sceneflow_finalpass_test.txt").write_text(
        "".join(" ".join(pair) + "\n" for pair in pairs), encoding="utf-8"
    )
    return pairs


def _outputs(disparity: np.ndarray) -> list[SimpleNamespace]:
    """One disparity tensor as Neat returns it, NHWC."""
    array = disparity.astype(np.float32).reshape(1, *VIEW, 1)
    return [SimpleNamespace(to_numpy=lambda copy, array=array: array.copy() if copy else array)]


def _device_outputs(frame: np.ndarray) -> list[SimpleNamespace]:
    """What the double's device returns: a disparity that follows every pixel of both views and their order."""
    return _outputs(frame[:, : VIEW[1]].sum(axis=-1) - 0.5 * frame[:, VIEW[1] :].sum(axis=-1))


class FakeRunner:
    """Replaces only the device runner: each result depends on its input, and pull returns results in push order.

    Like the device, it reads a pushed frame when its result is pulled and holds only a weak reference to it, so a
    script that releases a frame before its result arrives fails.
    """

    def __init__(self) -> None:
        self.outputs_of: Callable[[np.ndarray], list[SimpleNamespace]] = _device_outputs
        self.queued: deque[weakref.ref] = deque()
        self.received: list[np.ndarray] = []
        self.events: list[str] = []
        self.pushed = self.pulled = 0

    def push(self, tensors: list[np.ndarray]) -> bool:
        (tensor,) = tensors
        self.queued.append(weakref.ref(tensor))
        self.received.append(tensor.copy())
        self.pushed += 1
        return True

    def pull(self, timeout_ms: int) -> SimpleNamespace | None:
        if not self.queued:
            return None

        tensor = self.queued.popleft()()
        assert tensor is not None, "the script released a frame before its result arrived"
        self.pulled += 1
        return SimpleNamespace(tensors=self.outputs_of(tensor))

    def run(self, tensors: list[np.ndarray], timeout_ms: int) -> list[SimpleNamespace]:
        return self.outputs_of(tensors[0])

    def close_input(self) -> None:
        self.events.append("close_input")

    def close(self) -> None:
        self.events.append("close")


@pytest.fixture
def neat(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, load_script: Any) -> SimpleNamespace:
    """PyNeat for the scripts, installed after load_script's stand-in: every runner is the double, and each prepared
    frame reaches it as an owned HWC array."""
    package = tmp_path / "package"
    package.mkdir()
    (package / f"{LIGHTSTEREO_ID}_w16a16_mpk.tar.gz").touch()
    state = SimpleNamespace(runner=FakeRunner(), loaded=[], run_options=None, options=None)

    class Model:
        def __init__(self, path: str, options: SimpleNamespace) -> None:
            state.loaded.append(Path(path).name)
            state.options = options

        def build(self, tensors: list[np.ndarray], run_options: Any = None) -> FakeRunner:
            state.run_options = run_options
            return state.runner

    stage = SimpleNamespace

    def from_numpy(array: np.ndarray, copy: bool, image_format: str) -> np.ndarray:
        assert copy and image_format == "RGB"
        return np.array(array, copy=True)

    monkeypatch.setitem(
        sys.modules,
        "pyneat",
        stage(
            __version__="3.0.0",
            build_info=lambda: {"version": "3.0.0"},
            Model=Model,
            ModelOptions=lambda: stage(preprocess=stage(resize=stage())),
            RunOptions=stage,
            InputKind=stage(Image="Image"),
            AutoFlag=stage(On="On"),
            ResizeMode=stage(Stretch="Stretch"),
            NormalizePreset=stage(ImageNet="ImageNet"),
            PixelFormat=stage(RGB="RGB"),
            Tensor=stage(from_numpy=from_numpy),
        ),
    )
    return state


def test_inference_main_saves_the_disparity_of_the_side_by_side_views(
    tmp_path: Path,
    neat: SimpleNamespace,
    load_script: Callable[[str], ModuleType],
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("cv2")
    inference = load_script("inference")
    rng = np.random.default_rng(0)
    views = [tmp_path / "left.png", tmp_path / "right.png"]
    frame = rng.integers(0, 256, (VIEW[0], 2 * VIEW[1], 3), dtype=np.uint8)
    for path, view in zip(views, np.split(frame, 2, axis=1)):
        _view_png(path, view)
    output = tmp_path / "out/disparity.npy"

    arguments = ["--model-package-dir", str(tmp_path / "package"), "--input", *map(str, views)]
    assert inference.main([*arguments, "--output", str(output)]) == 0

    # The double's disparity follows every pixel of both views and their order.
    expected = _device_outputs(frame)[0].to_numpy(copy=True).reshape(VIEW)
    np.testing.assert_array_equal(np.load(output), expected, strict=True)
    assert (
        capsys.readouterr().out
        == f"{output}: median disparity {float(np.median(expected)):.2f} px on the 960x540 grid\n"
    )


def test_each_pair_runs_side_by_side_and_scores_average_over_pairs(
    tmp_path: Path, neat: SimpleNamespace, load_script: Callable[[str], ModuleType]
) -> None:
    accuracy = load_script("accuracy")
    dataset = tmp_path / "scene_flow"
    sparse, dense, _ = _test_list(dataset, accuracy.TEST_LIST)
    disparities = iter([sparse + 4, dense + 1, dense + 1])
    # The first pair's disparity is 4 px off its 10 counted pixels; the other two are 1 px off every pixel.
    neat.runner.outputs_of = lambda frame: _outputs(next(disparities))
    mpk = tmp_path / "model.tar.gz"
    mpk.touch()

    accuracy.main(
        ["--mpk", f"model={mpk}", "--dataset", f"scene-flow-val={dataset}", "--output", str(tmp_path / "output")]
    )

    # Neat stretches the joined frame, which leaves these 960x540 views as they are, and normalizes it.
    preprocess = neat.options.preprocess
    assert (preprocess.kind, preprocess.resize.enable, preprocess.resize.mode) == ("Image", "On", "Stretch")
    assert preprocess.preset == "ImageNet"
    assert neat.loaded == [f"{LIGHTSTEREO_ID}_staged_mpk.tar.gz"]
    # The left view fills the first 960 columns of the frame and the right view the rest, as RGB pixels for Neat.
    frames = neat.runner.received
    assert [(frame.shape, frame.dtype) for frame in frames] == [((540, 1920, 3), np.uint8)] * 3
    assert (frames[0][0, 959].tolist(), frames[0][0, 960].tolist()) == ([60] * 3, [90] * 3)
    report = json.loads((tmp_path / "output/model-report.json").read_text(encoding="utf-8"))
    result = report["datasets"]["scene-flow-val"]
    assert (result["split"], result["evaluated_samples"], result["available_samples"]) == ("test", 3, 3)
    assert set(result["details"]) == {"inference_seconds"}
    # Each pair scores alone: EPE 4, 1 and 1 px, D1-all 100% (4 px is over 3 px and 5% of 50), 0% and 0%. Their mean
    # is 2 px and 33.3%; their median would be 1 px and 0%, and pooling the pixels about 1 px and 0%.
    assert result["metrics"] == pytest.approx({"epe": 2.0, "d1_all": 100 / 3})


def test_queued_disparities_match_synchronous_infer_and_the_fp32_frames(
    tmp_path: Path, neat: SimpleNamespace, load_script: Callable[[str], ModuleType]
) -> None:
    accuracy, scene_flow = load_script("accuracy"), load_script("scene_flow")
    # Two pairs past the queue depth.
    pairs = _textured_pairs(tmp_path, accuracy.QUEUE_DEPTH + 2)

    with load_script("inference").LightstereoL(tmp_path / "package") as model:
        with contextlib.closing(accuracy.predict(model, tmp_path, pairs)) as predictions:
            queued = list(predictions)
        expected = []
        for pair in pairs:
            left, right = (accuracy.read_view(tmp_path / name) for name in pair[:2])
            expected.append(model.infer(left, right))

    # The queued frames, once normalized, are the frames the FP32 baseline scores, in list order.
    for received, pair in zip(neat.runner.received, pairs, strict=True):
        frame, _ = accuracy.read_pair(tmp_path, pair)
        normalized = (received.astype(np.float32) / np.float32(255) - scene_flow.MEAN) / scene_flow.STD
        np.testing.assert_array_equal(normalized, frame, strict=True)
    assert len(queued) == len(expected)
    for (disparity, truth), synchronous in zip(queued, expected):
        np.testing.assert_array_equal(disparity, synchronous, strict=True)
        np.testing.assert_array_equal(truth, np.full(VIEW, 50.0, np.float32), strict=True)
    assert len({disparity.tobytes() for disparity, _ in queued}) == len(pairs)
    assert accuracy.mean_errors(pairs, iter(queued)) == accuracy.mean_errors(
        pairs, iter(zip(expected, (truth for _, truth in queued)))
    )


def test_baseline_scores_the_onnx_as_accuracy_scores_the_mpk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    baseline = load_script("baseline_accuracy")
    accuracy = baseline.accuracy
    dataset = tmp_path / "scene_flow"
    sparse, dense, _ = _test_list(dataset, accuracy.TEST_LIST)
    outputs = iter([sparse + 4, dense + 1, dense + 1])
    feeds: list[np.ndarray] = []

    class Session:
        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def run(self, names: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            feeds.append(inputs["stereo"])
            return [next(outputs).reshape(1, 1, 540, 960)]

    converted = tmp_path / "converted"
    converted.mkdir()
    (converted / "model.onnx").touch()
    opened = []
    monkeypatch.setattr(baseline.onnx_baseline, "open_session", lambda graph: opened.append(graph.name) or Session())
    output = tmp_path / "results"

    baseline.main(["--model-dir", str(converted), "--dataset", f"scene-flow-val={dataset}", "--output", str(output)])

    # The ONNX takes the frame channels-first, the layout surgery.py exports: [1, 3, 540, 1920].
    assert [feed.shape for feed in feeds] == [(1, 3, 540, 1920)] * 3
    scene_flow = load_script("scene_flow")
    np.testing.assert_allclose(feeds[0][0, :, 0, 960], (90 / 255 - scene_flow.MEAN) / scene_flow.STD, rtol=1e-6)
    # The same disparities score as test_each_pair_runs_side_by_side_and_scores_average_over_pairs scores them.
    assert opened == ["model.onnx"]
    result = json.loads((output / "reference.json").read_text(encoding="utf-8"))
    assert (result["evaluated_samples"], result["available_samples"]) == (3, 3)
    (reference,) = result["reference_metrics"]
    assert reference["metrics"] == pytest.approx({"epe": 2.0, "d1_all": 100 / 3}, abs=1e-4)
