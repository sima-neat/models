from __future__ import annotations

import io
import json
import sys
import tarfile
from collections.abc import Callable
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
MODEL_DIR = ROOT / "models" / "raft_stereo_realtime"
# Floors under the w16a16 fidelity published on 8 fidelity pairs, cosine 0.99983 and mean absolute error 0.176 px.
# They apply to the 5 pairs model.yaml selects.
FIDELITY_FLOORS = {"w16a16": {"cosine_similarity": 0.999, "mean_absolute_error": 0.25}}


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


def test_calibration_data_is_the_first_pairs_of_the_seeded_order_for_the_named_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calibration: ModuleType
) -> None:
    dataset = _cal_archive(tmp_path / "cal.tgz", 6)
    defines, generator, iterable = MagicMock(), MagicMock(), MagicMock()
    monkeypatch.setitem(sys.modules, "afe.apis.defines", defines)
    monkeypatch.setitem(sys.modules, "sima_utils.data.data_generator", generator)
    monkeypatch.setitem(sys.modules, "afe.core.utils", iterable)

    data = calibration.prepare_calibration_data(dataset, 2, 42, "stereo")

    defines.InputName.assert_called_once_with("stereo")
    ((inputs,), _) = generator.DataGenerator.call_args
    (frames,) = inputs.values()
    expected, _ = calibration.read_pairs(dataset, calibration.selected_pairs(dataset, 42, 0, 2))
    np.testing.assert_array_equal(frames, expected)
    assert list(inputs) == [defines.InputName.return_value]
    iterable.convert_data_generator_to_iterable.assert_called_once_with(generator.DataGenerator.return_value)
    assert data is iterable.convert_data_generator_to_iterable.return_value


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


def test_interface_is_the_native_scene_flow_pair_and_the_left_views_disparity(surgery: ModuleType) -> None:
    # Scene Flow views are 960x540; the graph pads them to 544 rows itself, so Neat's resize leaves a pair as it is.
    assert surgery.INTERFACE == {"stereo": [1, 3, 540, 1920], "disparity": [1, 1, 540, 960]}
    assert surgery.PADDED_HEIGHT % 32 == 0 and surgery.PADDED_HEIGHT - surgery.HEIGHT == 2 * surgery.PAD
    # Upstream's realtime evaluation: 7 iterations over a 4-level correlation pyramid of radius 4.
    assert (surgery.ITERATIONS, surgery.LEVELS, surgery.RADIUS) == (7, 4, 4)


def _export(surgery: ModuleType, case: str) -> onnx.ModelProto:
    """The side-by-side frame sliced into its halves and summed into the disparity through a 1x1 Conv, or one fault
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
        "width": np.array([3]),
        "zero": np.array([0]),
        "half": np.array([960]),
        "end": np.array([1920]),
    }
    if case == "constants":
        constants["table"] = np.zeros(1000, np.float32)
    initializers = [onnx.numpy_helper.from_array(value, name) for name, value in constants.items()]
    nodes = [
        helper.make_node("Slice", ["stereo", "zero", "half", "width"], ["left"]),
        helper.make_node("Slice", ["stereo", "half", "end", "width"], ["right_view"]),
        helper.make_node("Add", ["left", "right_view"], ["sum"]),
        helper.make_node("Conv", ["sum", "weight"], ["disparity"]),
    ]
    if case == "edge_pad":
        nodes.insert(0, helper.make_node("Pad", ["stereo", "pads"], ["padded"], mode="edge"))
        initializers.append(onnx.numpy_helper.from_array(np.array([0, 0, 2, 0, 0, 0, 2, 0]), "pads"))
    if case == "grid_sample":
        nodes.append(helper.make_node("GridSample", ["sum", "grid"], ["sampled"]))
        initializers.append(onnx.numpy_helper.from_array(np.zeros((1, 1, 1, 2), np.float32), "grid"))
    if case == "abs":
        nodes.append(helper.make_node("Abs", ["sum"], ["magnitude"]))
    if case == "shape_arithmetic":
        nodes.append(helper.make_node("Shape", ["sum"], ["unused"]))
    graph = helper.make_graph(nodes, "fixture", inputs, [output], initializers)
    opset = OPSET + 1 if case == "opset" else OPSET
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("valid", None),
        ("opset", "requires opset"),
        ("two_inputs", "Expected inputs and outputs"),
        ("shape", "Unexpected dtype or shape"),
        ("edge_pad", r"still holds \['Pad'\]"),
        ("grid_sample", r"still holds \['GridSample'\]"),
        ("abs", r"still holds \['Abs'\]"),
        ("shape_arithmetic", r"still holds \['Shape'\]"),
        ("constants", "constant values"),
    ],
)
def test_export_must_keep_the_stereo_interface_and_mla_operators(
    tmp_path: Path, case: str, error: str | None, surgery: ModuleType
) -> None:
    path = tmp_path / "model.onnx"
    onnx.save(_export(surgery, case), path)

    if error is None:
        surgery.validate_export(path, max_constants=1000)
    else:
        with pytest.raises(ValueError, match=error):
            surgery.validate_export(path, max_constants=1000)


def test_normalize_joins_the_views_and_applies_the_imagenet_mean_and_std(surgery: ModuleType) -> None:
    left = np.zeros((540, 960, 3), np.float32)
    right = np.full((540, 960, 3), 255, np.float32)

    frame = surgery.normalize(left, right)

    assert frame.shape == (1, 3, 540, 1920) and frame.dtype == np.float32
    np.testing.assert_allclose(frame[0, :, 0, 0], -surgery.MEAN / surgery.STD, rtol=1e-6)
    np.testing.assert_allclose(frame[0, :, 0, 960], (1 - surgery.MEAN) / surgery.STD, rtol=1e-6)


def test_disparity_comparison_rejects_shape_nan_and_excess_error(surgery: ModuleType) -> None:
    expected = np.random.RandomState(0).uniform(0, 192, (1, 1, 540, 960)).astype(np.float32)

    assert surgery.compare_disparity(expected, expected + 0.004) == pytest.approx(0.004, abs=1e-4)
    with pytest.raises(ValueError, match="differs from PyTorch by 0.02"):
        surgery.compare_disparity(expected, expected + 0.02)
    with pytest.raises(ValueError, match="non-finite"):
        surgery.compare_disparity(expected, np.full_like(expected, np.nan))
    with pytest.raises(ValueError, match="Unexpected"):
        surgery.compare_disparity(expected, expected[:, :, :-1])


def test_synthetic_pair_shifts_the_right_view_by_a_disparity_growing_down_the_image(surgery: ModuleType) -> None:
    pytest.importorskip("torch")
    left, right = surgery.stereo_pair(123)

    assert left.shape == right.shape == (540, 960, 3)
    # Row r of the right view samples the left view's texture d = 8 + 40 r / 540 columns further right.
    for row, disparity in ((0, 8), (270, 28)):
        np.testing.assert_allclose(right[row, :100], left[row, disparity : disparity + 100], atol=1e-3)
    assert np.array_equal(surgery.stereo_pair(123)[1], right)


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


@pytest.mark.parametrize("case", ["valid", "two_inputs", "output", "two_mla", "host"])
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
    monkeypatch.setattr(compile_module, "ort", SimpleNamespace(InferenceSession=Session))

    report = compile_module.measure_fidelity(
        tmp_path / "model.onnx", SimpleNamespace(execute=execute), tmp_path / "cal.tgz", fidelity, "w16a16"
    )

    assert onnx_inputs == [(1, 3, 2, 4)] * 2
    assert (report["model_id"], report["build_profile_id"], report["samples"]) == ("raft_stereo_realtime", "w16a16", 2)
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
    profile = "w16a16"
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

    assert compile_module.component_parameters(model_dir, "w16a16", component_id) == {
        "precision": "w16a16",
        "calibration_bins": 2048,
        "calibration_samples": 4,
    }
    with pytest.raises(ValueError, match="unsupported precision"):
        load_script("quantize").quantization_config({"precision": "w4a16", "calibration_bins": 2048})


@pytest.mark.parametrize(
    ("precision", "activations", "weights"),
    [("w8a8", "quantization_scheme", "quantization_scheme"), ("w16a16", "bfloat16_scheme", "bfloat16_scheme")],
)
def test_quantization_is_the_afe_builder_chain_with_histogram_calibration(
    precision: str,
    activations: str,
    weights: str,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
) -> None:
    defines = MagicMock()
    monkeypatch.setitem(sys.modules, "afe.apis.defines", defines)

    config = load_script("quantize").quantization_config({"precision": precision, "calibration_bins": 2048})

    builder = defines.default_quantization.with_activation_quantization
    builder.assert_called_once_with(getattr(defines, activations).return_value)
    chain = builder.return_value.with_weight_quantization
    chain.assert_called_once_with(getattr(defines, weights).return_value)
    chain = chain.return_value.with_requantization_mode
    chain.assert_called_once_with(defines.RequantizationMode.sima)
    chain = chain.return_value.with_calibration
    chain.assert_called_once_with(defines.HistogramMSEMethod.return_value)
    defines.HistogramMSEMethod.assert_called_once_with(2048)
    chain = chain.return_value.with_channel_equalization
    chain.assert_called_once_with(False)
    chain = chain.return_value.with_smooth_quant
    chain.assert_called_once_with(False)
    # with_activation_quantization turns per-token quantization on for BF16; these builds turn it off.
    chain = chain.return_value.with_per_token_quant
    chain.assert_called_once_with(False)
    assert config is chain.return_value


def _declared_profiles() -> list[str]:
    return [profile["id"] for profile in load_metadata(MODEL_DIR)["build_profiles"]]


@pytest.fixture
def afe_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> SimpleNamespace:
    """compile.py with AFE stand-ins that record each step."""
    compile_module = load_script("compile")
    events: list[str] = []
    build = SimpleNamespace(
        compile=compile_module, events=events, source=tmp_path / "model.onnx", calibration=[]
    )

    def prepare_calibration_data(dataset: Path, count: int, seed: int, input_name: str) -> str:
        build.calibration.append((dataset, count, seed, input_name))
        return "calibration data"

    def compile_mpk(output_path: str, log_level: int) -> None:
        events.append("compile")
        Path(output_path).mkdir(parents=True)
        (Path(output_path) / "model_mpk.tar.gz").write_bytes(b"mpk")

    def quantize(**kwargs: Any) -> MagicMock:
        events.append("quantize")
        return build.quantized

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
    monkeypatch.setattr(compile_module, "load_model", build.load_model)
    monkeypatch.setattr(compile_module, "onnx_source", build.onnx_source)
    monkeypatch.setattr(compile_module, "measure_fidelity", measure_fidelity)
    build.audit_mpk = compile_module.audit_mpk
    monkeypatch.setattr(compile_module, "audit_mpk", lambda archive: events.append(f"audit {archive.name}"))
    return build


@pytest.mark.parametrize("profile_id", _declared_profiles())
def test_compile_measures_fidelity_before_the_mla_compile(
    tmp_path: Path, afe_build: SimpleNamespace, profile_id: str
) -> None:
    recipe = afe_build.compile
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)
    output_dir = tmp_path / "out"

    archive = recipe.compile_model(afe_build.source, output_dir, profile_id, tmp_path / "cal.tgz", tmp_path / "fid")

    seed = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]["seed"]
    assert afe_build.calibration == [(tmp_path / "cal.tgz", parameters["calibration_samples"], seed, "stereo")]
    # The importer and fidelity both read the published graph, and fidelity runs before the MLA compile.
    (graph,), importer = afe_build.onnx_source.call_args
    assert graph == str(afe_build.source)
    assert importer == {"shape_dict": {"stereo": (1, 3, 540, 1920)}, "layout": "NCHW", "flexible_batch_size": True}
    assert afe_build.fidelity_source == afe_build.source
    assert afe_build.events == ["quantize", "fidelity", "compile", "audit model_mpk.tar.gz"]
    quantize = afe_build.load_model.return_value.quantize.call_args.kwargs
    assert quantize["calibration_data"] == "calibration data"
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


def test_model_calibrates_and_compares_disparity_on_scene_flow_cal() -> None:
    model = load_metadata(MODEL_DIR)
    assert model["components"][0]["interface"]["format"] == "onnx"
    # model.yaml holds w8a8 back until an INT8 recipe keeps the accuracy.
    assert [profile["id"] for profile in model["build_profiles"]] == ["w16a16"]
    largest = max(profile["components"][0]["parameters"]["calibration_samples"] for profile in model["build_profiles"])
    fidelity = model["numerical_fidelity"]
    # Calibration takes the first pairs of the seeded order, so the fidelity pairs must start after them.
    assert fidelity["selection"]["offset"] >= largest
    assert fidelity["dataset"]["variant"] == "cal" and fidelity["outputs"] == ["disparity"]
    assert model["license"]["redistribution"] == "allowed"


def test_compiled_build_holds_the_audited_mpk_and_a_disparity_fidelity_report(
    compiled: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    (archive,) = (compiled / "model").glob("*_mpk.tar.gz")
    load_script("compile").audit_mpk(archive)
    report = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))
    (metric,) = report["metrics"]
    assert metric["name"] == "disparity"
    assert np.isfinite([metric["mean_absolute_error"], metric["cosine_similarity"]]).all()
    floor = FIDELITY_FLOORS[build_profile]
    assert metric["cosine_similarity"] >= floor["cosine_similarity"], metric
    assert metric["mean_absolute_error"] <= floor["mean_absolute_error"], metric
