"""Host checks of the detection kernel against its NumPy reference, and of the inference class, its CLI and the accuracy
loop on fake runners that return raw values."""

from __future__ import annotations

import io
import json
import shutil
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

CELLS = 89523
REGIONS = 300
FORMATS = ["int8", "bf16"]
needs_gcc = pytest.mark.skipif(shutil.which("gcc") is None, reason="the detection kernel is built with gcc")


def to_bf16(values: np.ndarray) -> np.ndarray:
    """The upper half of each float32, rounded to nearest with ties to even."""
    bits = np.ascontiguousarray(values, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def from_bf16(values: np.ndarray) -> np.ndarray:
    return (values.astype(np.uint32) << 16).view(np.float32)


def quantize(values: np.ndarray, raw: Any) -> tuple[np.ndarray, np.ndarray]:
    """The values in a component's raw format, and the real values that format holds."""
    if raw.scale is None:
        stored = to_bf16(values)
        return stored, from_bf16(stored)
    stored = np.clip(np.rint(values * raw.scale) + raw.zero_point, -128, 127).astype(np.int8)
    return stored, (stored.astype(np.float32) - raw.zero_point) * np.float32(1 / raw.scale)


def padded(rows: np.ndarray) -> np.ndarray:
    """The MLA pads each row to 16 channels. The padding holds a large value that would show if it were read."""
    width = -(-rows.shape[1] // 16) * 16
    filler = 100 if rows.dtype == np.int8 else to_bf16(np.float32([1000]))[0]
    return np.pad(rows, ((0, 0), (0, width - rows.shape[1])), constant_values=filler)


def limits(inference: ModuleType) -> dict[str, float]:
    detector = inference.FasterRcnnResnet50FpnV2
    return {
        "score_threshold": detector.SCORE_THRESHOLD,
        "nms_threshold": detector.NMS_THRESHOLD,
        "min_size": detector.BOX_MIN_SIZE,
        "limit": detector.MAX_DETECTIONS,
    }


def map_cells(case: str) -> np.ndarray:
    """Backbone output rows: 256 features, 3 objectness values and 12 box deltas, as surgery.py scales them."""
    rng = np.random.default_rng(0)
    cells = np.empty((CELLS, 271), np.float32)
    cells[:, :256] = np.abs(rng.normal(0, 0.6, (CELLS, 256)))
    cells[:, 256:259] = rng.normal(-4, 2.5, (CELLS, 3)) / 16
    cells[:, 259:] = rng.normal(0, 0.15, (CELLS, 12))
    if case != "many":
        # A shift of 100 anchor widths moves every box out of the picture, where clipping leaves it empty.
        cells[:, 259::4] = 50
    if case == "few":
        kept = [5000, 70000, 85000]
        cells[kept, 256:259] = 1
        cells[kept, 259::4] = 0
    return cells


@needs_gcc
@pytest.mark.parametrize("kind", FORMATS)
@pytest.mark.parametrize("case", ["many", "few", "none"])
def test_kernel_proposes_and_pools_like_the_reference(
    case: str, kind: str, load_script: Callable[[str], ModuleType]
) -> None:
    pytest.importorskip("cv2")
    inference, calibration = load_script("inference"), load_script("calibration")
    # The scale must reach the shift of 50 in the cases that need it.
    scale = 40.0 if case == "many" else 2.0
    raw = inference.RawFormat(scale, -20) if kind == "int8" else inference.RawFormat()
    grid_raw = inference.RawFormat(50.0, -100) if kind == "int8" else inference.RawFormat()
    stored, real = quantize(map_cells(case), raw)
    # Neat's view of the padded output: its shape leaves out the padding, and its strides step over it.
    stored = padded(stored)[None, None, :, :271]
    rows = raw.rows(stored, CELLS, 271)
    picture = (1066.67, 800.0)
    kernel = inference.DetectionKernel(800, 1344, REGIONS, 25)

    boxes = kernel.proposals(rows, 16, 2, picture)
    grid = np.full((200, 96, 256), grid_raw.zero_point, grid_raw.dtype)
    kernel.pool(rows, boxes, grid, grid_raw, 0)

    features, objectness, deltas = calibration.split_cells(real.T[None, :, None])
    expected = calibration.propose(objectness, deltas, picture)
    assert len(expected) == REGIONS if case == "many" else (0 < len(expected) < REGIONS) == (case == "few")
    np.testing.assert_allclose(boxes, expected, atol=2e-3)
    if case == "many":
        # Clipping leaves boxes on all four edges of the picture.
        assert (boxes.min(axis=0)[:2] == 0).all()
        np.testing.assert_allclose(boxes.max(axis=0)[2:], picture)

    want = calibration.tile_regions(calibration.roi_align(features, boxes))
    if kind == "int8":
        want = np.clip(want * grid_raw.scale + grid_raw.zero_point, -128, 127)
        assert np.abs(grid - want).max() < 0.51
    else:
        np.testing.assert_allclose(from_bf16(grid), want, atol=0.01, rtol=0.005)


@needs_gcc
@pytest.mark.parametrize("kind", FORMATS)
def test_kernel_clears_the_regions_of_a_fuller_frame(kind: str, load_script: Callable[[str], ModuleType]) -> None:
    inference = load_script("inference")
    raw = inference.RawFormat(40.0, -20) if kind == "int8" else inference.RawFormat()
    stored, _ = quantize(map_cells("many"), raw)
    rows = raw.rows(stored, CELLS, 271)
    kernel = inference.DetectionKernel(800, 1344, REGIONS, 25)
    boxes = kernel.proposals(rows, 16, 2, (1344, 800))
    fresh, reused = (np.full((200, 96, 256), raw.zero_point, raw.dtype) for _ in range(2))

    kernel.pool(rows, boxes, reused, raw, 0)
    kernel.pool(rows, boxes[:7], reused, raw, len(boxes))
    kernel.pool(rows, boxes[:7], fresh, raw, 0)

    np.testing.assert_array_equal(reused, fresh)


@needs_gcc
def test_pooling_reads_the_map_edge_for_a_region_at_the_input_corner(
    load_script: Callable[[str], ModuleType],
) -> None:
    pytest.importorskip("cv2")
    inference, calibration = load_script("inference"), load_script("calibration")
    raw = inference.RawFormat()
    stored, real = quantize(map_cells("many"), raw)
    # Boxes in each corner of the input, one smaller than a map cell, and one of the whole input.
    boxes = np.float32(
        [[0, 0, 30, 40], [1300, 760, 1344, 800], [1343, 799, 1344, 800], [0, 790, 5, 800], [0, 0, 1344, 800]]
    )
    grid = np.zeros((200, 96, 256), np.uint16)

    inference.DetectionKernel(800, 1344, REGIONS, 25).pool(raw.rows(stored, CELLS, 271), boxes, grid, raw, 0)

    features, _, _ = calibration.split_cells(real.T[None, :, None])
    want = calibration.tile_regions(calibration.roi_align(features, boxes))
    np.testing.assert_allclose(from_bf16(grid), want, atol=0.01, rtol=0.005)


def box_head_rows(count: int, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 2.5, (count, 91)).astype(np.float32)
    return logits, rng.normal(0, 1, (count, 364)).astype(np.float32)


def as_output(rows: np.ndarray) -> np.ndarray:
    """Region rows in the box head's ONNX layout."""
    return np.ascontiguousarray(rows.T.reshape(1, -1, 25, 12))


@needs_gcc
@pytest.mark.parametrize("kind", FORMATS)
@pytest.mark.parametrize("count", [REGIONS, 9, 0])
def test_kernel_detections_match_the_reference(count: int, kind: str, load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("cv2")
    inference, baseline = load_script("inference"), load_script("baseline_accuracy")
    logits, deltas = box_head_rows(REGIONS)
    logit_raw = inference.RawFormat(10.0, 3) if kind == "int8" else inference.RawFormat()
    delta_raw = inference.RawFormat(30.0, -5) if kind == "int8" else inference.RawFormat()
    (logits, real_logits), (deltas, real_deltas) = quantize(logits, logit_raw), quantize(deltas, delta_raw)
    logits, deltas = padded(logits), padded(deltas)
    rng = np.random.default_rng(2)
    corners = rng.uniform(0, 700, (count, 2))
    proposals = np.concatenate([corners, corners + rng.uniform(1, 400, (count, 2))], axis=1).astype(np.float32)
    picture = (1066.67, 800.0)

    kernel = inference.DetectionKernel(800, 1344, REGIONS, 25)
    logit_rows, delta_rows = logit_raw.rows(logits, REGIONS, 91), delta_raw.rows(deltas, REGIONS, 364)
    found = kernel.detections(logit_rows, delta_rows, proposals, picture, **limits(inference))

    expected = baseline.decode_detections([as_output(real_logits), as_output(real_deltas)], proposals, picture)
    assert len(expected) == min(100, len(expected)) and bool(len(expected)) == bool(count)
    np.testing.assert_allclose(found, expected, atol=2e-3)


@needs_gcc
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("name", ["logit", "dx", "dy", "dw", "dh"])
def test_kernel_rejects_box_head_values_that_are_not_finite(
    name: str, value: float, load_script: Callable[[str], ModuleType]
) -> None:
    inference = load_script("inference")
    raw, boxes = inference.RawFormat(), np.float32([[0, 0, 50, 50]])
    logits, deltas = box_head_rows(REGIONS)
    # Class 7 is a detection, whose box is read.
    logits[0, 7] = 20
    if name == "logit":
        logits[0, 40] = value
    else:
        deltas[0, 7 * 4 + ["dx", "dy", "dw", "dh"].index(name)] = value
    logits, deltas = to_bf16(logits), to_bf16(deltas)
    logit_rows, delta_rows = raw.rows(logits, REGIONS, 91), raw.rows(deltas, REGIONS, 364)
    kernel = inference.DetectionKernel(800, 1344, REGIONS, 25)

    with pytest.raises(RuntimeError, match="the box head returned .* not finite"):
        kernel.detections(logit_rows, delta_rows, boxes, (1344, 800), **limits(inference))


@needs_gcc
@pytest.mark.parametrize("value", [np.nan, -np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("name", ["objectness", "dx", "dy", "dw", "dh"])
def test_kernel_rejects_proposal_values_that_are_not_finite(
    name: str, value: float, load_script: Callable[[str], ModuleType]
) -> None:
    inference = load_script("inference")
    cells = map_cells("many")
    # The second anchor of this cell ranks first in its level, so its offsets are read.
    cells[5000, 257] = 1
    cells[5000, 257 if name == "objectness" else 263 + ["dx", "dy", "dw", "dh"].index(name)] = value
    stored = to_bf16(cells)
    rows = inference.RawFormat().rows(stored, CELLS, 271)
    kernel = inference.DetectionKernel(800, 1344, REGIONS, 25)

    with pytest.raises(RuntimeError, match="the backbone returned .* not finite"):
        kernel.proposals(rows, 16, 2, (1344, 800))


@needs_gcc
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_a_feature_that_is_not_finite_fails_its_frame_and_leaves_no_trace_in_the_next(
    value: float, load_script: Callable[[str], ModuleType], runtime: SimpleNamespace, tmp_path: Path
) -> None:
    inference = load_script("inference")
    set_formats(runtime, inference, "bf16")
    write_package(tmp_path / "package", "bf16")
    # The bad frame fills every region of the grid and the next one only a few.
    bad, good = map_cells("many"), map_cells("few")
    bad[:, 100] = value
    bad, good = (FakeTensor(to_bf16(cells)[None, None], "BFloat16") for cells in (bad, good))

    with inference.FasterRcnnResnet50FpnV2(tmp_path / "package") as model:
        with pytest.raises(RuntimeError, match="the backbone returned a feature that is not finite"):
            model.box_head_inputs([bad], 1344, 800)
        ([after], _) = model.box_head_inputs([good], 1344, 800)
    with inference.FasterRcnnResnet50FpnV2(tmp_path / "package") as model:
        ([fresh], _) = model.box_head_inputs([good], 1344, 800)

    np.testing.assert_array_equal(after.array, fresh.array)


def test_inference_declares_the_sizes_and_gains_of_the_converted_graphs(
    load_script: Callable[[str], ModuleType],
) -> None:
    pytest.importorskip("onnx")
    detector, surgery = load_script("inference").FasterRcnnResnet50FpnV2, load_script("surgery")
    names = "INPUT_HEIGHT INPUT_WIDTH REGIONS GRID_ROWS PITCH CHANNELS CLASSES OBJECTNESS_GAIN DELTA_GAIN".split()

    assert {name: getattr(detector, name) for name in names} == {name: getattr(surgery, name) for name in names}


def test_raw_rows_step_over_padding_and_reject_another_layout(load_script: Callable[[str], ModuleType]) -> None:
    raw = load_script("inference").RawFormat(4.0, 1)
    values = np.zeros((1, 25, 12, 96), np.int8)

    for rows in (values, values[..., :91], values.reshape(300, 96), values[..., :91][:, :, None]):
        assert raw.rows(rows, REGIONS, 91).stride == 96
    assert raw.rows(np.zeros((1, 25, 12, 91), np.int8), REGIONS, 91).stride == 91

    for rows in (
        values.astype(np.float32),
        # Channels before regions, every second channel, padding between grid rows, too few channels, too few regions.
        values.transpose(0, 3, 1, 2),
        np.zeros((300, 192), np.int8)[:, ::2],
        np.zeros((1, 25, 13, 96), np.int8)[:, :, :12],
        values[..., :90],
        values[:, :24],
    ):
        with pytest.raises(ValueError, match="evenly spaced rows of 91 int8 values"):
            raw.rows(rows, REGIONS, 91)


class FakeTensor:
    """A PyNeat tensor stand-in. As in PyNeat, its type can be relabeled and NumPy cannot view BF16."""

    def __init__(self, array: np.ndarray, dtype: str = "Int8") -> None:
        self.array, self.dtype = array, dtype

    def to_numpy(self, copy: bool = True) -> np.ndarray:
        assert self.dtype != "BFloat16", "PyNeat has no NumPy view of BF16"
        return self.array.copy() if copy else self.array


# Raw formats of the fake components, as their MPK manifests state them. BF16 components cast instead.
QUANTIZATION = {
    "backbone": ([[60.0, -10]], {271: [[40.0, -20]]}),
    "box_head": ([[50.0, -100]], {91: [[10.0, 3]], 364: [[30.0, -5]]}),
}


def write_package(directory: Path, kind: str = "int8") -> list[Path]:
    """MPKs whose manifests hold only the conversions that the inference class reads."""
    directory.mkdir()
    mpks = []
    for role, (entry, outputs) in QUANTIZATION.items():
        steps = []
        if kind == "int8":
            steps.append({"kernel": "quantization_transform", "params": {"channel_params": entry}})
            for channels, parameters in outputs.items():
                params = {"channel_params": parameters, "output_shapes": [[1, 25, 12, channels]]}
                steps.append({"kernel": "dequantization_transform", "params": params})
        else:
            steps.append({"kernel": "cast_transform", "params": {"in_dtype": "float32", "out_dtype": "bfloat16"}})
            for channels in outputs:
                params = {"in_dtype": "bfloat16", "out_dtype": "float32", "output_shapes": [[1, 25, 12, channels]]}
                steps.append({"kernel": "cast_transform", "params": params})
        # The MLA pads the channels between its input and output steps, and a slice drops the padding.
        plugins = [{"processor": "EV74", "config_params": step} for step in [*steps, {"kernel": "slice_transform"}]]
        plugins.append({"processor": "MLA", "config_params": {}})
        content = json.dumps({"plugins": plugins}).encode()
        path = directory / f"faster_rcnn_resnet50_fpn_v2_{kind}_{role}_mpk.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            member = tarfile.TarInfo("model_mpk.json")
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
        mpks.append(path)
    return mpks


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """PyNeat whose components return the same outputs for every frame and keep the inputs they were given.

    The backbone's output hides its padding in the strides, and the box head's two outputs show it as extra channels.
    """
    pyneat = MagicMock(__version__="test")
    pyneat.TensorDType.BFloat16, pyneat.TensorDType.UInt16 = "BFloat16", "UInt16"
    pyneat.Tensor.from_numpy.side_effect = lambda array, **_: FakeTensor(np.array(array))
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    state = SimpleNamespace(pyneat=pyneat, raw={}, options=[], frames=[], grids=[], closed=[])

    def output(values: np.ndarray, raw: Any, *shape: int) -> FakeTensor:
        stored, _ = quantize(values, raw)
        return FakeTensor(padded(stored).reshape(1, *shape, -1), "BFloat16" if raw.scale is None else "Int8")

    def backbone(inputs: list[FakeTensor], timeout_ms: int) -> list[FakeTensor]:
        state.frames.append(inputs[0].array)
        cells = output(map_cells("many"), state.raw[271], 1, CELLS)
        cells.array = cells.array[..., :271]
        return [cells]

    def box_head(inputs: list[FakeTensor], timeout_ms: int) -> list[FakeTensor]:
        state.grids.append(inputs[0].array)
        logits, deltas = box_head_rows(REGIONS)
        return [output(logits, state.raw[91], 25, 12), output(deltas, state.raw[364], 25, 12)]

    def runner(name: str, run: Callable) -> SimpleNamespace:
        return SimpleNamespace(run=run, close=lambda: state.closed.append(name))

    def model(path: str, options: Any) -> MagicMock:
        state.options.append(options)
        return MagicMock(build=lambda inputs, run_options: runner("backbone", backbone))

    pyneat.Model.side_effect = model
    pyneat.Graph.return_value.build.side_effect = lambda inputs, options: runner("box_head", box_head)
    return state


def set_formats(state: SimpleNamespace, inference: ModuleType, kind: str) -> None:
    for _, outputs in QUANTIZATION.values():
        for channels, ((scale, zero_point),) in outputs.items():
            state.raw[channels] = inference.RawFormat(scale, zero_point) if kind == "int8" else inference.RawFormat()


@needs_gcc
@pytest.mark.parametrize("kind", FORMATS)
def test_inference_joins_both_components_and_returns_boxes_in_frame_pixels(
    kind: str, load_script: Callable[[str], ModuleType], runtime: SimpleNamespace, tmp_path: Path
) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("cv2")
    inference, calibration = load_script("inference"), load_script("calibration")
    baseline = load_script("baseline_accuracy")
    set_formats(runtime, inference, kind)
    write_package(tmp_path / "package", kind)
    frame = np.zeros((480, 640, 3), np.uint8)

    with inference.FasterRcnnResnet50FpnV2(tmp_path / "package", max_frame_width=640, max_frame_height=480) as model:
        found = model.infer(frame)
        np.testing.assert_array_equal(model.infer(frame), found)
        regions = model.region_values()

    _, real = quantize(map_cells("many"), runtime.raw[271])
    features, objectness, deltas = calibration.split_cells(real.T[None, :, None])
    picture = (640 * 800 / 480, 800)
    proposals = calibration.propose(objectness, deltas, picture)
    outputs = [as_output(quantize(rows, runtime.raw[rows.shape[1]])[1]) for rows in box_head_rows(REGIONS)]
    expected = baseline.decode_detections(outputs, proposals, picture)
    expected[:, :4] *= 480 / 800
    np.testing.assert_allclose(found, expected, atol=2e-3)
    np.testing.assert_array_equal(runtime.grids[0], runtime.grids[1])
    # The box head receives each proposal's pooled map in its own cell and in the box head's input format.
    grid_raw = inference.RawFormat(50.0, -100) if kind == "int8" else inference.RawFormat()
    want = calibration.tile_regions(calibration.roi_align(features, proposals))
    if kind == "int8":
        want = np.clip(want * grid_raw.scale + grid_raw.zero_point, -128, 127)
        assert np.abs(runtime.grids[0] - want).max() < 0.51
    else:
        np.testing.assert_allclose(from_bf16(runtime.grids[0]), want, atol=0.01, rtol=0.005)
    # The benchmark feeds the box head float32 regions, whose quantization must give the raw grid back.
    assert regions.dtype == np.float32 and regions.any()
    np.testing.assert_array_equal(quantize(regions, grid_raw)[0], runtime.grids[1])
    assert runtime.closed == ["box_head", "backbone"]


def test_a_package_with_a_step_that_reorders_raw_values_is_rejected(
    load_script: Callable[[str], ModuleType], tmp_path: Path
) -> None:
    detector = load_script("inference").FasterRcnnResnet50FpnV2
    plugin = {"processor": "EV74", "config_params": {"kernel": "tessellation_transform"}}
    content = json.dumps({"plugins": [plugin]}).encode()
    with tarfile.open(tmp_path / "a_mpk.tar.gz", "w:gz") as archive:
        member = tarfile.TarInfo("model_mpk.json")
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))

    with pytest.raises(ValueError, match="unexpected tessellation_transform step"):
        detector._raw_formats(tmp_path / "a_mpk.tar.gz")


@needs_gcc
def test_a_failed_frame_closes_the_runners_and_the_next_one_builds_new_ones(
    load_script: Callable[[str], ModuleType],
    runtime: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inference = load_script("inference")
    set_formats(runtime, inference, "int8")
    write_package(tmp_path / "package")
    frame = np.zeros((48, 64, 3), np.uint8)

    with inference.FasterRcnnResnet50FpnV2(tmp_path / "package") as model:
        with monkeypatch.context() as patch:
            patch.setattr(model, "detections", MagicMock(side_effect=RuntimeError("failed")))
            with pytest.raises(RuntimeError, match="failed"):
                model.infer(frame)
        assert runtime.closed == ["box_head", "backbone"]
        assert len(model.infer(frame))


def test_the_package_must_hold_one_mpk_per_component(
    load_script: Callable[[str], ModuleType], runtime: SimpleNamespace, tmp_path: Path
) -> None:
    detector = load_script("inference").FasterRcnnResnet50FpnV2
    _, box_head = write_package(tmp_path / "package")
    box_head.unlink()

    with pytest.raises(ValueError, match="expected one .*box_head_mpk.tar.gz"):
        detector(tmp_path / "package")
    with pytest.raises(FileNotFoundError):
        detector(tmp_path / "absent")


@needs_gcc
def test_cli_prints_detections_with_buffers_sized_to_the_image(
    load_script: Callable[[str], ModuleType],
    runtime: SimpleNamespace,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    inference = load_script("inference")
    set_formats(runtime, inference, "int8")
    write_package(tmp_path / "package")
    image = tmp_path / "frame.png"
    pixels = np.random.default_rng(0).integers(0, 256, (60, 90, 3), np.uint8)
    assert cv2.imwrite(str(image), pixels)

    assert inference.main(["--model-package-dir", str(tmp_path / "package"), "--input", str(image)]) == 0

    np.testing.assert_array_equal(runtime.frames[0], pixels[:, :, ::-1])
    options = runtime.options[0].preprocess
    assert (options.input_max_width, options.input_max_height) == (90, 60)
    lines = capsys.readouterr().out.splitlines()
    assert lines and all(line.startswith("class=") for line in lines)


def test_cli_names_the_missing_compiler(
    load_script: Callable[[str], ModuleType],
    runtime: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    inference = load_script("inference")
    write_package(tmp_path / "package")
    assert cv2.imwrite(str(tmp_path / "frame.png"), np.zeros((60, 90, 3), np.uint8))
    monkeypatch.setattr(inference.shutil, "which", lambda name: None)

    with pytest.raises(SystemExit, match="2"):
        inference.main(["--model-package-dir", str(tmp_path / "package"), "--input", str(tmp_path / "frame.png")])

    assert "error: gcc not found" in capsys.readouterr().err
    runtime.pyneat.Model.assert_not_called()


def test_accuracy_keeps_an_image_without_detections_in_the_scored_population(
    load_script: Callable[[str], ModuleType],
    runtime: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cv2 = pytest.importorskip("cv2")
    accuracy = load_script("accuracy")
    (tmp_path / "val2017").mkdir()
    records = []
    for index, (height, width) in enumerate([(20, 30), (40, 10), (25, 25)]):
        assert cv2.imwrite(str(tmp_path / "val2017" / f"{index}.png"), np.full((height, width, 3), index, np.uint8))
        records.append({"id": 100 + index, "file_name": f"{index}.png", "width": width, "height": height})

    # The second image has no detections, and each other box names its image.
    detector = MagicMock()
    detector.return_value.__enter__.return_value.infer.side_effect = lambda image: np.float32(
        [[1, 2, 4, 8, 0.5, image[0, 0, 0] + 1]] if image[0, 0, 0] != 1 else np.empty((0, 6))
    )
    detector.INPUT_WIDTH, detector.INPUT_HEIGHT, detector.REGIONS = 1344, 800, 300
    truth = MagicMock()
    truth.getImgIds.return_value = [record["id"] for record in records]
    truth.loadImgs.return_value = records
    monkeypatch.setattr(accuracy, "FasterRcnnResnet50FpnV2", detector)
    monkeypatch.setattr(accuracy, "COCO", lambda path: truth)
    monkeypatch.setattr(accuracy, "COCOeval_faster", MagicMock())
    monkeypatch.setattr(accuracy, "coco_stats", lambda scorer, metrics, max_detections: {"coco_map": 0.5})
    backbone, box_head = write_package(tmp_path / "package")
    args = ["--mpk", f"backbone={backbone}", "--mpk", f"box_head={box_head}"]

    assert accuracy.main([*args, "--dataset", f"coco-2017-val={tmp_path}", "--output", str(tmp_path / "out")]) == 0

    np.testing.assert_array_equal(
        truth.loadRes.call_args.args[0], [[100, 1, 2, 3, 6, 0.5, 1], [102, 1, 2, 3, 6, 0.5, 3]]
    )
    assert accuracy.COCOeval_faster.return_value.params.imgIds == [100, 101, 102]
    # Neat's buffers fit the widest and the tallest image.
    assert detector.call_args.kwargs == {"max_frame_width": 30, "max_frame_height": 40}
    report = json.loads((tmp_path / "out" / "model-report.json").read_text())["datasets"]["coco-2017-val"]
    assert (report["evaluated_samples"], report["available_samples"]) == (3, 3)


def test_accuracy_helpers_load_without_pyneat(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cv2")
    monkeypatch.setitem(sys.modules, "pyneat", None)
    accuracy = load_script("accuracy")

    rows = accuracy.coco_rows(np.float32([[1, 2, 4, 8, 0.5, 90]]), 7)

    np.testing.assert_array_equal(rows, [[7, 1, 2, 3, 6, 0.5, 90]])


def test_the_baseline_loads_without_pyneat_or_the_model_compiler(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("cv2", "onnx", "onnxruntime"):
        pytest.importorskip(name)
    for name in ("pyneat", "afe", "sima_utils"):
        monkeypatch.setitem(sys.modules, name, None)

    load_script("baseline_accuracy")


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["coco-2017-val"]["evaluated_samples"] == 5000
