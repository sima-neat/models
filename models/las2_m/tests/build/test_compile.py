from __future__ import annotations

import io
import json
import sys
import tarfile
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import onnx
import pytest
from model_registry.model import load_model as load_metadata
from onnx import TensorProto, helper
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parents[2]
VIEW_BYTES = 352 * 640 * 4


def _png(value: int, size: tuple[int, int] = (960, 540)) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", size, (value, value, value)).save(stream, format="PNG")
    return stream.getvalue()


def _pfm(disparity: np.ndarray) -> bytes:
    """A little-endian one-channel PFM, which stores its rows from the bottom."""
    height, width = disparity.shape
    return f"Pf\n{width} {height}\n-1.0\n".encode() + np.flipud(disparity).astype("<f4").tobytes()


def _tar(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return path


def _cal_archive(path: Path, pairs: int) -> Path:
    """The scene-flow cal layout. A pair's index is the grey level of its left view, with 100 more in the right one,
    and its disparity."""
    files = {}
    for index in range(pairs):
        files[f"left/{index}.png"], files[f"right/{index}.png"] = _png(index), _png(index + 100)
        files[f"disparity/{index}.pfm"] = _pfm(np.full((540, 960), index, np.float32))
    lines = [f"left/{index}.png right/{index}.png disparity/{index}.pfm\n" for index in range(pairs)]
    files["cal.txt"] = "".join(lines).encode()
    return _tar(path, {f"scene_flow/{name}": content for name, content in files.items()})


def test_calibration_and_fidelity_take_later_spans_of_one_seeded_order(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    dataset = _cal_archive(tmp_path / "cal.tgz", 6)
    order = calibration.selected_pairs(dataset, 42, 0, 6)

    assert len(set(order)) == 6 and calibration.selected_pairs(dataset, 42, 2, 3) == order[2:5]
    frames = calibration.prepare_calibration_data(dataset, 2, 42)
    np.testing.assert_array_equal(frames, calibration.read_pairs(dataset, order[:2])[0])
    with pytest.raises(ValueError, match="needs 7 pairs"):
        calibration.selected_pairs(dataset, 42, 2, 5)


def test_frames_hold_the_left_view_above_the_right_and_disparities_follow_the_scale(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration, scene_flow = load_script("calibration"), load_script("scene_flow")
    dataset = _cal_archive(tmp_path / "cal.tgz", 4)

    frames, truths = calibration.read_pairs(dataset, [("left/3.png", "right/3.png", "disparity/3.pfm")])

    assert frames.shape == (1, 704, 640, 3) and frames.dtype == np.float32
    grey = (np.array([3, 103], np.float32) / 255 - scene_flow.MEAN[0]) / scene_flow.STD[0]
    np.testing.assert_allclose(frames[0, [351, 352], 7, 0], grey, rtol=1e-6)
    # 640 of 960 columns: 3 px become 2 px.
    assert truths.shape == (1, 352, 640) and np.allclose(truths, 2)
    with pytest.raises(ValueError, match="expected a 960x540 view"):
        scene_flow.preprocess_image(_png(0, (1242, 375)))

    wide_frames, wide_truths = calibration.read_pairs(
        dataset, [("left/3.png", "right/3.png", "disparity/3.pfm")], width=1280
    )
    # Twice as many columns for the same view: 3 px become 4 px.
    assert wide_frames.shape == (1, 704, 1280, 3) and np.allclose(wide_frames[0, [351, 352], 7, 0], grey, rtol=1e-6)
    assert wide_truths.shape == (1, 352, 1280) and np.allclose(wide_truths, 4)


def test_true_disparities_come_from_the_pixels_the_scaled_and_cropped_view_shows(
    load_script: Callable[[str], ModuleType],
) -> None:
    rows, columns = np.mgrid[:540, :960].astype(np.float32)
    model_disparity = load_script("scene_flow").model_disparity

    # Pixel centre (y, x) of the model's grid lies at ((y + 4.5) * 1.5, (x + 0.5) * 1.5) of the source.
    np.testing.assert_allclose(model_disparity(rows)[[0, 351], 0] * 1.5, [6, 533])
    np.testing.assert_allclose(model_disparity(columns)[0, [0, 639]] * 1.5, [0, 959])
    # At 960 columns each one of the source keeps its own, and the rows do not change.
    np.testing.assert_array_equal(model_disparity(columns, 960)[0], np.arange(960))
    np.testing.assert_allclose(model_disparity(rows, 960)[[0, 351], 0], [6, 533])


STEM = "/network/fnet/backbone/stages_0/act"
TAIL = "/network/cost_agg/conv6"


def _gelu(prefix: str, value: str, result: str) -> list[onnx.NodeProto]:
    """The five operations the export writes a GELU as."""
    return [
        helper.make_node("Div", [value, "one"], [f"{result}/scaled"], name=f"{prefix}/Div"),
        helper.make_node("Erf", [f"{result}/scaled"], [f"{result}/erf"], name=f"{prefix}/Erf"),
        helper.make_node("Add", [f"{result}/erf", "one"], [f"{result}/shifted"], name=f"{prefix}/Add"),
        helper.make_node("Mul", [value, f"{result}/shifted"], [f"{result}/gated"], name=f"{prefix}/Mul"),
        helper.make_node("Mul", [f"{result}/gated", "one"], [result], name=f"{prefix}/Mul_1"),
    ]


def _export(path: Path) -> Path:
    """The stem's convolution and GELU, a convolution of the cost volume, the aggregation's tail with a GELU and a fused
    convolution, then a read-out with both softmaxes and a layout operation."""
    nodes = [
        helper.make_node("Conv", ["stereo", "weight"], ["patches"], name="/network/fnet/backbone/proj/Conv"),
        *_gelu(STEM, "patches", "stem"),
        helper.make_node("Conv", ["stem", "weight"], ["cost"], name="/network/Conv"),
        *_gelu(f"{TAIL}/act", "cost", "active"),
        helper.make_node("Conv", ["active", "weight"], ["raised"], name=f"{TAIL}/Conv"),
        helper.make_node("Relu", ["raised"], ["tail"], name=f"{TAIL}/Relu"),
        helper.make_node("Softmax", ["tail"], ["bins"], name="bins", axis=1),
        helper.make_node("Softmax", ["tail"], ["weights"], name="weights", axis=1),
        helper.make_node("Mul", ["bins", "weights"], ["blend"], name="blend"),
        helper.make_node("Identity", ["blend"], ["disparity"], name="copy"),
    ]
    shape = [1, 3, 704, 640]
    constants = {"weight": np.ones((3, 3, 1, 1), np.float32), "one": np.ones((), np.float32)}
    graph = helper.make_graph(
        nodes,
        "fixture",
        [helper.make_tensor_value_info("stereo", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("disparity", TensorProto.FLOAT, shape)],
        [onnx.numpy_helper.from_array(value, name) for name, value in constants.items()],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
    return path


@pytest.mark.parametrize(
    ("profile_id", "expected"),
    [
        (
            "w8a8_mixed",
            {
                "/network/fnet/backbone/proj/Conv": "bfloat16",
                f"{STEM}/Mul_1": "bfloat16",
                "/network/Conv": "int8",
                f"{TAIL}/Relu": "bfloat16",
                **dict.fromkeys(["bins", "weights", "blend", "copy"], "bfloat16"),
            },
        ),
        ("w16a16", {"/network/Conv": "int8", f"{TAIL}/act/Mul_1": "int8", f"{TAIL}/Relu": "bfloat16"}),
    ],
)
def test_builds_are_marked_where_their_fused_groups_change_precision(
    profile_id: str, expected: dict[str, str], tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    source = onnx.load(_export(tmp_path / "model.onnx"))

    marked = load_script("quantize").apply_mixed_precision(source, profile_id)

    marks = [node for node in marked.graph.node if node.op_type == "AnnotatePrecision"]
    assert {node.name.removesuffix("/AnnotatePrecision"): node.attribute[0].s.decode() for node in marks} == expected
    assert not any(node.op_type == "AnnotatePrecision" for node in source.graph.node)


@pytest.mark.parametrize(
    "parameters",
    [
        {"precision": "w8a8"},
        {"precision": "w8a8", "bf16_regions": ["readout", "neck"]},
        {"precision": "w16a16", "int8_regions": ["views", "views"]},
        {"precision": "w16a16", "int8_regions": ["readout"]},
    ],
)
def test_a_build_names_known_regions_and_keeps_the_readout_bf16(
    parameters: dict[str, object], load_script: Callable[[str], ModuleType]
) -> None:
    with pytest.raises(ValueError, match="_regions"):
        load_script("quantize").moved_regions(parameters)


class _Precision(Enum):
    INT_8 = "int8"
    BFLOAT_16 = "bfloat16"


@pytest.mark.parametrize(
    ("changed", "error"),
    [
        ({}, None),
        ({"/network/Conv": "bfloat16"}, r"\['/network/Conv'\]: bfloat16"),
        ({"blend": "int8"}, r"\['blend'\]: int8"),
        ({f"{STEM}/Mul_1": "int8"}, r"Mul_1'\]: int8"),
        ({f"{TAIL}/act/Mul_1": "bfloat16"}, r"Mul_1'\]: bfloat16"),
        ({"bins": None}, "expected 2 BF16 softmaxes, found 1"),
        ({f"{TAIL}/act/Mul_1": None}, "expected 2 GELUs, found 1"),
    ],
)
def test_build_fails_when_an_operation_runs_at_another_precision(
    changed: dict[str, str | None],
    error: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
) -> None:
    quantize = load_script("quantize")
    monkeypatch.setitem(sys.modules, "afe.core.configs", SimpleNamespace(QuantizationPrecision=_Precision))
    operators = {name: "SoftmaxOp" for name in ("bins", "weights")}
    operators |= {name: "GeluOp" for name in (f"{STEM}/Mul_1", f"{TAIL}/act/Mul_1")}
    precisions = {f"{STEM}/Mul_1": "bfloat16", "/network/Conv": "int8", f"{TAIL}/act/Mul_1": "int8"}
    precisions |= dict.fromkeys([f"{TAIL}/Conv", "bins", "weights", "blend"], "bfloat16") | changed

    def node(name: str, precision: str) -> SimpleNamespace:
        operation = type(operators.get(name, "OtherOp"), (), {})()
        config = SimpleNamespace(quantization_precision=SimpleNamespace(value=_Precision(precision)))
        return SimpleNamespace(source_node_names=[name], ir=SimpleNamespace(operation=operation, quant_config=config))

    nodes = [node(name, precision) for name, precision in precisions.items() if precision]
    quantized = SimpleNamespace(_net=SimpleNamespace(iter_nodes_recursive=lambda: nodes))
    source = onnx.load(_export(tmp_path / "model.onnx"))
    parameters = {"precision": "w8a8", "bf16_regions": ["readout", "aggregation_tail", "backbone_stem"]}

    if error is None:
        quantize.require_mixed_precision(quantized, source, parameters)
    else:
        with pytest.raises(RuntimeError, match=error):
            quantize.require_mixed_precision(quantized, source, parameters)


def _write_mpk(path: Path, processors: list[str], width: int = 640) -> None:
    view_bytes = VIEW_BYTES * width // 640
    plugins = [
        {"sequence": index, "processor": processor, "config_params": {}, "output_nodes": [{"size": view_bytes}]}
        for index, processor in enumerate(processors)
    ]
    manifest = {"input_nodes": [{"name": "stereo", "size": 2 * 3 * view_bytes}], "plugins": plugins}
    _tar(path, {"model.elf": b"elf", "model_mpk.json": json.dumps(manifest).encode()})


@pytest.mark.parametrize("processors", [["EV74", "MLA", "EV74"], ["MLA", "A65"], ["MLA", "MLA"]])
def test_mpk_audit_requires_one_mla_segment_without_host_code(
    tmp_path: Path, processors: list[str], load_script: Callable[[str], ModuleType]
) -> None:
    audit_mpk = load_script("compile").audit_mpk
    archive = tmp_path / "model_mpk.tar.gz"
    _write_mpk(archive, processors)

    if processors == ["EV74", "MLA", "EV74"]:
        audit_mpk(archive)
    else:
        with pytest.raises(RuntimeError):
            audit_mpk(archive)


def test_mpk_audit_requires_the_builds_width(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    audit_mpk = load_script("compile").audit_mpk
    archive = tmp_path / "model_mpk.tar.gz"
    _write_mpk(archive, ["EV74", "MLA", "EV74"], width=1280)

    audit_mpk(archive, 1280)
    with pytest.raises(RuntimeError, match="input interface"):
        audit_mpk(archive)


def test_wide_builds_run_the_same_regions_as_the_640_wide_ones(load_script: Callable[[str], ModuleType]) -> None:
    input_width = load_script("compile").input_width
    builds = {
        profile["id"]: dict(profile["components"][0]["parameters"])
        for profile in load_metadata(MODEL_DIR)["build_profiles"]
    }

    assert {name: input_width(name) for name in builds} == {
        f"{base}{suffix}": width
        for base in ("w8a8_mixed", "w16a16")
        for suffix, width in (("", 640), ("_iw960", 960), ("_iw1280", 1280))
    }
    for name, parameters in builds.items():
        parameters.pop("input_shape", None)
        assert parameters == builds[name.partition("_iw")[0]]


@pytest.mark.parametrize(
    ("profile_id", "width"), [("w8a8_mixed", 640), ("w16a16", 640), ("w8a8_mixed_iw1280", 1280), ("w16a16_iw960", 960)]
)
def test_compile_quantizes_measures_fidelity_and_copies_the_audited_mpk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
    profile_id: str,
    width: int,
) -> None:
    recipe = load_script("compile")
    source = _export(tmp_path / "model.onnx")
    dataset = _cal_archive(tmp_path / "cal.tgz", 21)
    calls = []

    def compile_mpk(output_path: str, log_level: int) -> None:
        calls.append("compile")
        Path(output_path).mkdir()
        _write_mpk(Path(output_path) / f"las2_m_{profile_id}_mpk.tar.gz", ["EV74", "MLA", "EV74"], width)

    quantized = MagicMock()
    quantized.compile.side_effect = compile_mpk
    quantized.execute.side_effect = lambda inputs, use_jax: [np.zeros((1, 352, width, 1), np.float32)]
    loaded = MagicMock()
    loaded.quantize.return_value = quantized
    onnx_source = MagicMock()
    reference = [np.ones((1, 1, 352, width))] * 5
    monkeypatch.setattr(recipe, "load_model", lambda importer, target: loaded)
    monkeypatch.setattr(recipe, "onnx_source", onnx_source)
    monkeypatch.setattr(recipe, "onnx_reference", lambda path, frames: calls.append(path) or reference)
    monkeypatch.setattr(recipe, "log_precisions", lambda quantized: calls.append("precisions"))
    monkeypatch.setattr(recipe, "require_mixed_precision", lambda quantized, model, parameters: calls.append("mixed"))
    if isinstance(recipe.InputName, MagicMock):
        monkeypatch.setattr(recipe, "InputName", str)

    archive = recipe.compile_model(source, tmp_path / "out", profile_id, dataset, dataset)

    # Fidelity runs the unmarked source, before the MLA compile.
    assert calls == ["precisions", "mixed", source, "compile"]
    assert onnx_source.call_args.args[0] != str(source)
    assert onnx_source.call_args.kwargs["shape_dict"] == {"stereo": (1, 3, 704, width)}
    assert archive == tmp_path / "out/model" / f"las2_m_{profile_id}_mpk.tar.gz" and archive.is_file()
    (metric,) = json.loads((tmp_path / "out/fidelity.json").read_text(encoding="utf-8"))["metrics"]
    assert metric["name"] == "disparity" and metric["mean_absolute_error"] == 1


def test_fidelity_pairs_follow_the_calibration_pairs() -> None:
    model = load_metadata(MODEL_DIR)
    counts = [profile["components"][0]["parameters"]["calibration_samples"] for profile in model["build_profiles"]]

    assert len(counts) == 6 and model["numerical_fidelity"]["selection"]["offset"] >= max(counts)


def test_compiled_build_holds_the_audited_mpk_and_a_disparity_fidelity_report(
    compiled: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    (archive,) = (compiled / "model").glob("*_mpk.tar.gz")
    compile_script = load_script("compile")
    compile_script.audit_mpk(archive, compile_script.input_width(build_profile))
    (metric,) = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))["metrics"]
    assert metric["name"] == "disparity"
    assert np.isfinite([metric["mean_absolute_error"], metric["cosine_similarity"]]).all()
