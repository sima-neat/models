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


def test_true_disparities_come_from_the_pixels_the_scaled_and_cropped_view_shows(
    load_script: Callable[[str], ModuleType],
) -> None:
    rows, columns = np.mgrid[:540, :960].astype(np.float32)
    model_disparity = load_script("scene_flow").model_disparity

    # Pixel centre (y, x) of the model's grid lies at ((y + 4.5) * 1.5, (x + 0.5) * 1.5) of the source.
    np.testing.assert_allclose(model_disparity(rows)[[0, 351], 0] * 1.5, [6, 533])
    np.testing.assert_allclose(model_disparity(columns)[0, [0, 639]] * 1.5, [0, 959])


def _export(path: Path) -> Path:
    """An INT8 convolution of the frame, then a read-out with both softmaxes and a layout operation."""
    nodes = [
        helper.make_node("Conv", ["stereo", "weight"], ["cost"], name="cost"),
        helper.make_node("Softmax", ["cost"], ["bins"], name="bins", axis=1),
        helper.make_node("Softmax", ["cost"], ["weights"], name="weights", axis=1),
        helper.make_node("Mul", ["bins", "weights"], ["blend"], name="blend"),
        helper.make_node("Identity", ["blend"], ["disparity"], name="copy"),
    ]
    shape = [1, 3, 704, 640]
    graph = helper.make_graph(
        nodes,
        "fixture",
        [helper.make_tensor_value_info("stereo", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("disparity", TensorProto.FLOAT, shape)],
        [onnx.numpy_helper.from_array(np.ones((3, 3, 1, 1), np.float32), "weight")],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
    return path


def test_only_the_readout_of_the_mixed_build_is_marked_bf16(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    quantize = load_script("quantize")
    source = onnx.load(_export(tmp_path / "model.onnx"))

    marked = quantize.apply_mixed_precision(source, "w8a8_mixed")
    marks = [node for node in marked.graph.node if node.op_type == "AnnotatePrecision"]

    assert [node.name.partition("/")[0] for node in marks] == ["bins", "weights", "blend", "copy"]
    assert {node.attribute[0].s for node in marks} == {b"bfloat16"}
    assert quantize.apply_mixed_precision(source, "w16a16") is source


class _Precision(Enum):
    INT_8 = "int8"
    BFLOAT_16 = "bfloat16"


@pytest.mark.parametrize(
    ("int8", "error"),
    [(["cost"], None), (["cost", "blend"], r"\['blend'\]: int8"), (["cost", "bins"], r"\['bins'\]: int8")],
)
def test_mixed_build_fails_when_a_readout_operation_runs_int8(
    int8: list[str],
    error: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
) -> None:
    quantize = load_script("quantize")
    monkeypatch.setitem(sys.modules, "afe.core.configs", SimpleNamespace(QuantizationPrecision=_Precision))

    def node(name: str) -> SimpleNamespace:
        precision = _Precision.INT_8 if name in int8 else _Precision.BFLOAT_16
        operation = type("SoftmaxOp" if name in ("bins", "weights") else "OtherOp", (), {})()
        config = SimpleNamespace(quantization_precision=SimpleNamespace(value=precision))
        return SimpleNamespace(source_node_names=[name], ir=SimpleNamespace(operation=operation, quant_config=config))

    nodes = [node(name) for name in ("cost", "bins", "weights", "blend")]
    quantized = SimpleNamespace(_net=SimpleNamespace(iter_nodes_recursive=lambda: nodes))
    source = onnx.load(_export(tmp_path / "model.onnx"))

    if error is None:
        quantize.require_mixed_precision(quantized, source)
    else:
        with pytest.raises(RuntimeError, match=error):
            quantize.require_mixed_precision(quantized, source)


def _write_mpk(path: Path, processors: list[str]) -> None:
    plugins = [
        {"sequence": index, "processor": processor, "config_params": {}, "output_nodes": [{"size": VIEW_BYTES}]}
        for index, processor in enumerate(processors)
    ]
    manifest = {"input_nodes": [{"name": "stereo", "size": 2 * 3 * VIEW_BYTES}], "plugins": plugins}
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


@pytest.mark.parametrize("profile_id", ["w8a8_mixed", "w16a16"])
def test_compile_quantizes_measures_fidelity_and_copies_the_audited_mpk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], profile_id: str
) -> None:
    recipe = load_script("compile")
    source = _export(tmp_path / "model.onnx")
    dataset = _cal_archive(tmp_path / "cal.tgz", 21)
    calls = []

    def compile_mpk(output_path: str, log_level: int) -> None:
        calls.append("compile")
        Path(output_path).mkdir()
        _write_mpk(Path(output_path) / f"las2_m_{profile_id}_mpk.tar.gz", ["EV74", "MLA", "EV74"])

    quantized = MagicMock()
    quantized.compile.side_effect = compile_mpk
    quantized.execute.side_effect = lambda inputs, use_jax: [np.zeros((1, 352, 640, 1), np.float32)]
    loaded = MagicMock()
    loaded.quantize.return_value = quantized
    onnx_source = MagicMock()
    reference = [np.ones((1, 1, 352, 640))] * 5
    monkeypatch.setattr(recipe, "load_model", lambda importer, target: loaded)
    monkeypatch.setattr(recipe, "onnx_source", onnx_source)
    monkeypatch.setattr(recipe, "onnx_reference", lambda path, frames: calls.append(path) or reference)
    monkeypatch.setattr(recipe, "log_precisions", lambda quantized: calls.append("precisions"))
    monkeypatch.setattr(recipe, "require_mixed_precision", lambda quantized, model: calls.append("mixed"))
    if isinstance(recipe.InputName, MagicMock):
        monkeypatch.setattr(recipe, "InputName", str)

    archive = recipe.compile_model(source, tmp_path / "out", profile_id, dataset, dataset)

    mixed = profile_id == "w8a8_mixed"
    # Fidelity runs the unmarked source, before the MLA compile.
    assert calls == ["precisions", *(["mixed"] if mixed else []), source, "compile"]
    assert (onnx_source.call_args.args[0] == str(source)) is not mixed
    assert onnx_source.call_args.kwargs["shape_dict"] == {"stereo": (1, 3, 704, 640)}
    assert archive == tmp_path / "out/model" / f"las2_m_{profile_id}_mpk.tar.gz" and archive.is_file()
    (metric,) = json.loads((tmp_path / "out/fidelity.json").read_text(encoding="utf-8"))["metrics"]
    assert metric["name"] == "disparity" and metric["mean_absolute_error"] == 1


def test_fidelity_pairs_follow_the_calibration_pairs() -> None:
    model = load_metadata(MODEL_DIR)
    counts = [profile["components"][0]["parameters"]["calibration_samples"] for profile in model["build_profiles"]]

    assert len(counts) == 2 and model["numerical_fidelity"]["selection"]["offset"] >= max(counts)


def test_compiled_build_holds_the_audited_mpk_and_a_disparity_fidelity_report(
    compiled: Path, load_script: Callable[[str], ModuleType]
) -> None:
    (archive,) = (compiled / "model").glob("*_mpk.tar.gz")
    load_script("compile").audit_mpk(archive)
    (metric,) = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))["metrics"]
    assert metric["name"] == "disparity"
    assert np.isfinite([metric["mean_absolute_error"], metric["cosine_similarity"]]).all()
