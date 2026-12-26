"""Host checks of RT-DETRv2 R50vd-m's calibration, query selection and precision marks, and of the compiled packages."""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import onnx
import pytest
from model_registry.model import load_model
from model_utils.compile import audit_float32_single_mla_mpk, component_parameters
from PIL import Image

PROPOSALS, WIDTH = 8400, 256


def test_images_become_rgb_over_255_and_fidelity_never_reuses_calibration_images(load_script, tmp_path) -> None:
    calibration = load_script("calibration")
    # The scored val2017 images never calibrate or measure fidelity.
    for split in ("cal2017", "val2017"):
        (tmp_path / split).mkdir()
        for index in range(8):
            Image.new("RGB", (4, 2), (255, 128, 0)).save(tmp_path / split / f"{index}.jpg")
    pixels = io.BytesIO()
    Image.new("RGB", (4, 2), (255, 128, 0)).save(pixels, format="PNG")

    calibrated = calibration.select_images(tmp_path, 42, 0, 5)
    measured = calibration.select_images(tmp_path, 42, 5, 3)
    image = calibration.preprocess_image(pixels.getvalue())

    assert {Path(name).name for name in calibrated + measured} == {f"{index}.jpg" for index in range(8)}
    assert {Path(name).parent.name for name in calibrated + measured} == {"cal2017"}
    assert image.shape == (3, 640, 640) and image.dtype == np.float32
    np.testing.assert_array_equal(image[:, 0, 0], np.array([1, 128 / 255, 0], np.float32))


def backbone_outputs(seed: int = 0) -> list[np.ndarray]:
    """NCHW feature maps, scores with ties, and box offsets."""
    rng = np.random.default_rng(seed)
    maps = [rng.normal(size=(1, WIDTH, side, side)).astype(np.float32) for side in (80, 40, 20)]
    scores = rng.normal(size=(1, PROPOSALS)).astype(np.float32)
    scores[0, rng.choice(PROPOSALS, 40, replace=False)] = scores.max()
    # Border cells, whose anchor touches the image edge, are among the best proposals too.
    scores[0, :5] = scores.max() + 1
    return [*maps, scores, rng.normal(scale=5, size=(1, PROPOSALS, 4)).astype(np.float32)]


def test_calibration_and_inference_select_the_same_queries(load_script) -> None:
    calibration = load_script("calibration")
    detector = load_script("inference").RtDetrV2R50vdM
    *maps, scores, offsets = backbone_outputs()

    *forwarded, selected, references = calibration.select_queries([*maps, scores, offsets])
    channels_last = [feature_map.transpose(0, 2, 3, 1) for feature_map in maps]
    selected_on_board, references_on_board = detector.select_queries(channels_last, scores, offsets)

    assert all(feature_map is kept for feature_map, kept in zip(maps, forwarded, strict=True))
    np.testing.assert_array_equal(selected_on_board, selected, strict=True)
    np.testing.assert_array_equal(references_on_board, references, strict=True)


def test_selected_queries_are_the_best_cells_and_their_boxes(load_script) -> None:
    calibration = load_script("calibration")
    *maps, scores, offsets = backbone_outputs()
    scores[:] = 0
    # The corner cell of the stride-8 map, and the cells at row 30, column 50 of it and row 20, column 10 of the next.
    corner, fine, coarse = 0, 30 * 80 + 50, 6400 + 20 * 40 + 10
    scores[0, [fine, corner, coarse]] = [3, 2, 1]

    *_, selected, references = calibration.select_queries([*maps, scores, offsets])

    np.testing.assert_array_equal(selected[0, 0], maps[0][0, :, 30, 50])
    np.testing.assert_array_equal(selected[0, 2], maps[1][0, :, 20, 10])
    # The corner's anchor touches the image border, where the reference implementation zeroes the features and ignores
    # the offset.
    np.testing.assert_array_equal(selected[0, 1], np.zeros(WIDTH))
    np.testing.assert_allclose(references[0, 1], np.full(4, 11.512925), rtol=1e-6)
    # A stride-8 anchor covers 0.05 of the image around its cell's center, and a stride-16 anchor 0.1.
    for row, cell, anchor in (
        (0, fine, [50.5 / 80, 30.5 / 80, 0.05, 0.05]),
        (2, coarse, [10.5 / 40, 20.5 / 40, 0.1, 0.1]),
    ):
        box = offsets[0, cell] + np.log(anchor) - np.log1p(-np.array(anchor))
        np.testing.assert_allclose(references[0, row], np.clip(box, -11.5129, 11.5129), atol=1e-3)


def afe_defines(monkeypatch) -> SimpleNamespace:
    """Stand in for the compiler's quantization definitions, which quantization_config imports when called."""
    names = "BiasCorrectionType HistogramMSEMethod QuantizationParams SkipCalibration bfloat16_scheme".split()
    defines = SimpleNamespace(**{name: MagicMock(name=name) for name in names})
    defines.quantization_scheme = lambda **settings: settings
    monkeypatch.setitem(sys.modules, "afe.apis.defines", defines)
    return defines


def test_each_declared_component_gets_the_formats_of_its_precision(load_script, model_dir, monkeypatch) -> None:
    quantize = load_script("quantize")
    seen = set()
    for profile in load_model(model_dir)["build_profiles"]:
        for component in ("backbone", "decoder"):
            defines = afe_defines(monkeypatch)
            parameters = component_parameters(model_dir, profile["id"], component)

            quantize.quantization_config(parameters)

            settings = defines.QuantizationParams.call_args.kwargs
            weights, activations = (settings[f"{kind}_quantization_scheme"] for kind in ("weight", "activation"))
            bf16 = defines.bfloat16_scheme.return_value
            assert (weights is bf16) == parameters["precision"].startswith("w16"), profile["id"]
            assert (activations is bf16) == parameters["precision"].endswith("a16"), profile["id"]
            # BF16 activations need no ranges, and INT8 activations need images to find them.
            calibrates = settings["calibration_method"] is not defines.SkipCalibration.return_value
            assert calibrates == ("calibration_samples" in parameters) == (activations is not bf16), profile["id"]
            seen.add((component, parameters["precision"]))
    # GridSample runs in BF16 only.
    assert ("decoder", "w8a8") not in seen


def backbone_graph() -> onnx.ModelProto:
    """Two ResNet operations, then fusion layers around the attention, and one output layer."""
    names = [
        "/resnet/embedder/Conv",
        "/resnet/encoder/Relu",
        "/encoder_input_proj.0/Conv",
        "/encoder/aifi.0/self_attn/Softmax",
        "/encoder/aifi.0/fc1/MatMul",
        "/encoder/fpn_blocks.0/Conv",
        "/decoder_input_proj.0/Conv",
    ]
    values = ["input", *(f"v{index}" for index in range(len(names) - 1)), "features_80"]
    nodes = [
        onnx.helper.make_node("Relu", [source], [target], name=name)
        for name, (source, target) in zip(names, pairwise(values), strict=True)
    ]
    ends = [
        onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 4]) for name in (values[0], values[-1])
    ]
    graph = onnx.helper.make_graph(nodes, "backbone", ends[:1], ends[1:])
    return onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)], ir_version=8)


def marked_precisions(model: onnx.ModelProto) -> dict[str, str]:
    return {
        node.name.removesuffix("/AnnotatePrecision"): onnx.helper.get_node_attr_value(node, "precision").decode()
        for node in model.graph.node
        if node.op_type == "AnnotatePrecision"
    }


@pytest.mark.parametrize(
    ("regions", "expected"),
    [
        # The fusion layer after the attention returns to INT8.
        (["attention", "outputs"], [None, "bfloat16", "bfloat16", "int8", "bfloat16"]),
        (["outputs"], [None, None, None, None, "bfloat16"]),
    ],
)
def test_marks_keep_the_convolutions_int8_and_the_named_regions_bf16(
    load_script, monkeypatch, regions, expected
) -> None:
    quantize = load_script("quantize")
    monkeypatch.setattr(quantize, "component_parameters", lambda *_: {"precision": "w8a8", "bf16_regions": regions})
    model = backbone_graph()
    names = [node.name for node in model.graph.node]

    marked = quantize.apply_mixed_precision(model, "w8a8_mixed_w16a16")

    onnx.checker.check_model(marked)
    marks = marked_precisions(marked)
    assert [marks.get(name) for name in names] == [None, None, *expected]
    assert [node.name for node in model.graph.node] == names, "the converted graph was changed"
    assert marked.graph.output[0].name == "features_80"


def test_a_fused_group_gets_one_mark_after_its_last_operation(load_script) -> None:
    helpers = load_script("utils.compile_helpers")
    operations = ["MatMul", "Add", "Relu", "MatMul", "Add", "Div", "Erf", "Add", "Mul", "Mul", "MatMul", "Softmax"]
    values = [f"v{index}" for index in range(len(operations) + 1)]
    nodes = [
        onnx.helper.make_node(operation, [source, "constant"], [target], name=f"{index}-{operation}")
        for index, (operation, (source, target)) in enumerate(zip(operations, pairwise(values), strict=True))
    ]
    # A second reader of its product keeps this MatMul apart from the Add.
    nodes.append(onnx.helper.make_node("MatMul", [values[-1], "constant"], ["product"], name="12-MatMul"))
    nodes.append(onnx.helper.make_node("Add", ["product", "constant"], ["sum"], name="13-Add"))
    nodes.append(onnx.helper.make_node("Relu", ["product"], ["other"], name="14-Relu"))
    model = onnx.helper.make_model(onnx.helper.make_graph(nodes, "backbone", [], []))

    marks = helpers.precision_marks(model, {node.name for node in nodes})

    ends = ["2-Relu", "4-Add", "9-Mul", "10-MatMul", "11-Softmax", "12-MatMul", "13-Add", "14-Relu"]
    assert marks == dict.fromkeys(ends, "bfloat16")


@pytest.mark.parametrize(
    ("regions", "message"),
    [(["neck", "outputs"], "distinct regions"), (["attention"], "name the outputs region")],
)
def test_backbones_neat_cannot_run_are_rejected(load_script, monkeypatch, regions, message) -> None:
    quantize = load_script("quantize")
    monkeypatch.setattr(quantize, "component_parameters", lambda *_: {"bf16_regions": regions})

    with pytest.raises(ValueError, match=message):
        quantize.apply_mixed_precision(backbone_graph(), "w8a8_mixed_w16a16")


def test_a_uniform_profile_compiles_the_converted_backbone(load_script, monkeypatch) -> None:
    quantize = load_script("quantize")
    monkeypatch.setattr(quantize, "component_parameters", lambda *_: {"precision": "w16a16"})
    model = backbone_graph()

    assert quantize.apply_mixed_precision(model, "w16a16") is model


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({}, None),
        ({"/encoder/aifi.0/self_attn/Softmax": "int8"}, "Softmax'] runs int8"),
        ({"/resnet/embedder/Conv": "bf16"}, "Conv'] runs bf16"),
        ({"/encoder/aifi.0/self_attn/Softmax": None}, "names the regions {'attention'}"),
    ],
)
def test_a_backbone_whose_marks_the_compiler_ignored_fails(load_script, monkeypatch, changed, message) -> None:
    precisions = SimpleNamespace(BFLOAT_16="bf16", INT_8="int8")
    monkeypatch.setitem(sys.modules, "afe.core.configs", SimpleNamespace(QuantizationPrecision=precisions))
    operations = {
        "/resnet/embedder/Conv": "int8",
        "/encoder/aifi.0/self_attn/Softmax": "bf16",
        "/decoder_input_proj.0/Conv": "bf16",
    } | changed
    nodes = [
        SimpleNamespace(
            ir=SimpleNamespace(
                quant_config=SimpleNamespace(quantization_precision=SimpleNamespace(value=precision or "bf16"))
            ),
            # The compiler gives an operation it cannot trace this name.
            source_node_names=[name if precision else "Not available"],
        )
        for name, precision in operations.items()
    ]
    # The compiler's iterator also yields nested networks, which have no operation.
    nodes.append(SimpleNamespace(ir=SimpleNamespace()))
    quantized = SimpleNamespace(_net=SimpleNamespace(iter_nodes_recursive=lambda: iter(nodes)))
    quantize = load_script("quantize")

    if message is None:
        quantize.require_mixed_precision(quantized, ["attention", "outputs"])
    else:
        with pytest.raises(RuntimeError, match=re.escape(message)):
            quantize.require_mixed_precision(quantized, ["attention", "outputs"])


def test_a_calibrating_profile_needs_its_dataset(load_script, tmp_path) -> None:
    compiler = load_script("compile")

    with pytest.raises(ValueError, match="needs --dataset"):
        compiler.compile_model([], "w8a8_mixed_w16a16", None, tmp_path, tmp_path / "output")


def test_outputs_name_the_graph_each_component_was_compiled_from(load_script, tmp_path) -> None:
    helpers = load_script("utils.compile_helpers")
    graphs = [tmp_path / "backbone.onnx", tmp_path / "decoder.onnx"]
    for name, graph in zip(helpers.COMPONENTS, graphs, strict=True):
        graph.write_text(f"converted {name}")
        (tmp_path / name / "mpk").mkdir(parents=True)
        (tmp_path / name / "mpk" / f"{name}_mpk.tar.gz").touch()
    (tmp_path / "backbone" / "marked.onnx").write_text("marked backbone")
    (tmp_path / "fidelity.json").touch()

    helpers.save_outputs(tmp_path, tmp_path / "output", "w8a8_mixed_w16a16", graphs)

    document = json.loads((tmp_path / "output" / "compile-outputs.json").read_text())
    assert document["derived_graphs"] == [
        {"component_id": "backbone", "sha256": hashlib.sha256(b"marked backbone").hexdigest()},
        {"component_id": "decoder", "sha256": hashlib.sha256(b"converted decoder").hexdigest()},
    ]


def test_each_mpk_runs_on_the_mla_with_the_declared_tensors(compiled, load_script) -> None:
    surgery = load_script("surgery")
    interfaces = {
        "backbone": ({"input": surgery.INPUT_SHAPE}, surgery.BACKBONE_OUTPUTS),
        "decoder": (surgery.DECODER_INPUTS, surgery.DECODER_OUTPUTS),
    }
    for component, (inputs, outputs) in interfaces.items():
        (archive,) = (compiled / component).glob("*_mpk.tar.gz")
        audit_float32_single_mla_mpk(archive, inputs, list(outputs.values()))
