from __future__ import annotations

import io
import json
import random
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.errors import ValidationError

OPSET = onnx_opset_version()
CLASSES = 400


def _write_video(path: Path, frame_count: int, fps: float) -> Path:
    """A 320x240 grey video that writes frame i's number in base 16: the left half's level is 16 times its last
    digit and the right half's 16 times its first, so a decoded frame gives its number back despite compression."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for index in range(frame_count):
        frame = np.full((240, 320, 3), 16 * (index // 16), np.uint8)
        frame[:, :160] = 16 * (index % 16)
        writer.write(frame)
    writer.release()
    return path


def _frame_numbers(calibration: ModuleType, clip: np.ndarray) -> list[int]:
    """The source frame of each preprocessed frame, from the grey levels of its left and right quarters."""
    levels = (clip * calibration.STD + calibration.MEAN) * 255
    last, first = levels[:, :, :56].mean(axis=(1, 2, 3)), levels[:, :, -56:].mean(axis=(1, 2, 3))
    return [round(low / 16) + 16 * round(high / 16) for low, high in zip(last, first)]


def _write_archive(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


def test_frame_indices_take_the_middle_window_of_the_video(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")

    centered = calibration.frame_indices(300, 30.0)
    short = calibration.frame_indices(50, 30.0)
    slower = calibration.frame_indices(250, 25.0)

    # 64 frames at 30 fps start at floor((300 - 64) / 2) = 118 and step 63 / 31 frames.
    assert len(centered) == 32 and centered[[0, 1, 16, 31]].tolist() == [118, 120, 150, 181]
    # A video shorter than the window starts at its first frame and repeats its last.
    assert short[0] == 0 and short[-1] == 49 and short[-3:].tolist() == [49, 49, 49]
    # At 25 fps the window covers 64 * 25 / 30 frames: about 53, from frame 98.
    assert slower[0] == 98 and slower[-1] == 150


def test_preprocessing_crops_the_center_and_normalizes_rgb(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    # A 280x256 frame already has a 256-pixel short side; its blue level is the column index.
    frame = np.zeros((256, 280, 3), np.uint8)
    frame[..., 0] = np.arange(280, dtype=np.uint8)

    result = calibration.preprocess_frame(frame)

    assert result.shape == (224, 224, 3) and result.dtype == np.float32
    # The crop starts at column ceil((280 - 224) / 2) = 28, and blue is the last RGB channel.
    np.testing.assert_allclose(result[0, [0, 223], 2], (np.array([28, 251]) / 255 - 0.45) / 0.225, rtol=1e-5)
    np.testing.assert_allclose(result[..., 0], -0.45 / 0.225, rtol=1e-6)


def test_preprocessing_resizes_the_short_side_to_256(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    portrait = np.full((640, 360, 3), 255, np.uint8)

    result = calibration.preprocess_frame(portrait)

    assert result.shape == (224, 224, 3)
    np.testing.assert_allclose(result, (1 - 0.45) / 0.225, rtol=1e-5)


def test_read_clip_returns_the_center_views_frames(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    # At 15 fps the window covers 32 frames, from floor((40 - 32) / 2) = 4.
    video = _write_video(tmp_path / "clip.mp4", 40, 15.0)

    clip = calibration.read_clip(video)

    assert clip.shape == (32, 224, 224, 3) and clip.dtype == np.float32
    assert _frame_numbers(calibration, clip) == list(range(4, 36))


def test_stacked_pathways_put_each_frame_below_the_previous_one(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    clip = np.arange(32 * 2 * 3 * 3, dtype=np.float32).reshape(32, 2, 3, 3)

    slow, fast = calibration.stacked_pathways(clip)
    batch = calibration.stacked_pathways(np.stack([clip, clip]))

    assert (slow.shape, fast.shape) == ((4 * 2, 3, 3), (32 * 2, 3, 3))
    np.testing.assert_array_equal(slow[2:4], clip[10])
    np.testing.assert_array_equal(slow[6:8], clip[31])
    np.testing.assert_array_equal(fast[2 * 5 + 1], clip[5, 1])
    assert [array.shape for array in batch] == [(2, 4 * 2, 3, 3), (2, 32 * 2, 3, 3)]


def test_split_names_skip_other_splits_and_macos_companions(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    files = {"cal/a.mp4": b"a", "cal/._a.mp4": b"", "val/b.mp4": b"b", "annotations/labels_cal.json": b"{}"}
    archive = _write_archive(tmp_path / "cal.tgz", files)

    assert calibration.split_names(archive, "cal") == ["cal/a.mp4"]
    with pytest.raises(ValueError, match="no .mp4 videos under train/"):
        calibration.split_names(archive, "train")


def test_seeded_names_are_the_declared_slice_of_a_seeded_shuffle(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    names = [f"cal/{index:02d}.mp4" for index in range(10)]
    for name in names:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    shuffled = list(names)
    random.Random(42).shuffle(shuffled)

    assert calibration.seeded_names(tmp_path, 42, 2, 5) == shuffled[2:7]
    with pytest.raises(ValueError, match="needs 11 cal videos"):
        calibration.seeded_names(tmp_path, 42, 1, 10)


def test_calibration_reads_the_selected_videos_from_the_archive(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    first = _write_video(tmp_path / "first.mp4", 40, 15.0).read_bytes()
    second = _write_video(tmp_path / "second.mp4", 34, 15.0).read_bytes()
    archive = _write_archive(tmp_path / "cal.tgz", {"cal/first.mp4": first, "cal/second.mp4": second})

    clips = calibration.read_clips(archive, ["cal/second.mp4", "cal/first.mp4"])
    sample = calibration.calibration_clips(archive, 1)

    assert [_frame_numbers(calibration, clip)[0] for clip in clips] == [1, 4]
    assert sample.shape == (1, 32, 224, 224, 3)
    with pytest.raises(ValueError, match="missing 1 requested videos"):
        calibration.read_clips(archive, ["cal/third.mp4"])


def test_validation_labels_come_from_the_labels_file(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    categories = [{"id": index, "name": f"action {index}"} for index in range(CLASSES)]
    labels = {
        "categories": categories,
        "videos": [{"id": 7, "file_name": "b.mp4"}, {"id": 2, "file_name": "a.mp4"}],
        "annotations": [{"video_id": 7, "category_id": 399}, {"video_id": 2, "category_id": 0}],
    }
    path = tmp_path / "annotations" / "labels_val.json"
    path.parent.mkdir()
    path.write_text(json.dumps(labels), encoding="utf-8")

    assert calibration.validation_labels(tmp_path) == {"val/a.mp4": 0, "val/b.mp4": 399}
    path.write_text(json.dumps({**labels, "categories": categories[1:]}), encoding="utf-8")
    with pytest.raises(ValueError, match="expected 400 validation classes, found 399"):
        calibration.validation_labels(tmp_path)


def _source_graph(surgery: ModuleType, logits_consumer: str = "Softmax") -> onnx.ModelProto:
    """The converted graph's head on both pathways' channel means, with the exporter's tensor names."""
    helper = onnx.helper
    weight = np.random.default_rng(3).standard_normal((6, CLASSES)).astype(np.float32)
    bias = np.linspace(-1, 1, CLASSES, dtype=np.float32)
    nodes = [
        helper.make_node("ReduceMean", ["slow"], ["slow_mean"], axes=[2, 3, 4]),
        helper.make_node("ReduceMean", ["fast"], ["fast_mean"], axes=[2, 3, 4]),
        helper.make_node("Concat", ["slow_mean", "fast_mean"], ["/head/Concat_output_0"], axis=1),
        helper.make_node("Transpose", ["/head/Concat_output_0"], ["/head/Transpose_output_0"], perm=[0, 2, 3, 4, 1]),
        helper.make_node("MatMul", ["/head/Transpose_output_0", "weight"], ["/head/projection/MatMul_output_0"]),
        helper.make_node("Add", ["bias", "/head/projection/MatMul_output_0"], [surgery.LOGITS]),
        helper.make_node(logits_consumer, [surgery.LOGITS], ["/head/act/Softmax_output_0"], axis=4)
        if logits_consumer == "Softmax"
        else helper.make_node(logits_consumer, [surgery.LOGITS], ["/head/act/Softmax_output_0"]),
        helper.make_node("Reshape", ["/head/act/Softmax_output_0", "shape"], ["probabilities"]),
    ]
    graph = helper.make_graph(
        nodes,
        "slowfast_head",
        [
            helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
            for name, shape in surgery.CLIP_SHAPES.items()
        ],
        [helper.make_tensor_value_info("probabilities", onnx.TensorProto.FLOAT, [1, CLASSES])],
        [
            onnx.numpy_helper.from_array(weight, "weight"),
            onnx.numpy_helper.from_array(bias, "bias"),
            onnx.numpy_helper.from_array(np.array([1, CLASSES], np.int64), "shape"),
        ],
    )
    # IR version 8, the first with opset 17, which every supported ONNX Runtime reads.
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=8)


def _shapes(values) -> dict[str, list[int]]:
    return {value.name: [dimension.dim_value for dimension in value.type.tensor_type.shape.dim] for value in values}


def test_surgery_stacks_the_inputs_and_cuts_the_head_before_its_softmax(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    onnxruntime = pytest.importorskip("onnxruntime")
    surgery = load_script("surgery")
    source = tmp_path / "model.onnx"
    onnx.save(_source_graph(surgery), source)
    rng = np.random.default_rng(5)
    clips = {name: rng.standard_normal(shape).astype(np.float32) for name, shape in surgery.CLIP_SHAPES.items()}

    cut = surgery.prepare_model(source, tmp_path / "graphs")

    graph = onnx.load(cut).graph
    assert _shapes(graph.input) == {"slow": [1, 3, 4 * 224, 224], "fast": [1, 3, 32 * 224, 224]}
    assert _shapes(graph.output) == {"logits": [1, CLASSES]}
    assert "Softmax" not in {node.op_type for node in graph.node}
    (probabilities,) = onnxruntime.InferenceSession(str(source)).run(None, clips)
    # Frame t's row h is row t*224 + h of the stacked input.
    stacked = {name: clip.reshape(1, 3, -1, 224) for name, clip in clips.items()}
    (logits,) = onnxruntime.InferenceSession(str(cut)).run(None, stacked)
    softmax = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
    np.testing.assert_allclose(softmax, probabilities, rtol=1e-5, atol=1e-7)


def test_surgery_requires_the_logits_to_feed_only_the_softmax(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    source = tmp_path / "model.onnx"
    onnx.save(_source_graph(surgery, logits_consumer="Sigmoid"), source)

    with pytest.raises(ValueError, match="not the head's softmax alone"):
        surgery.prepare_model(source, tmp_path / "graphs")


def _mpk_manifest(recipe: ModuleType) -> dict:
    """The manifest the Model Compiler wrote for the w8a8 build: EV74 quantization around one MLA segment."""
    return {
        "input_nodes": [{"name": name, "size": size} for name, size in recipe.INPUT_BYTES.items()],
        "plugins": [
            {"sequence": 1, "processor": "EV74", "config_params": {"kernel": "quantization_transform"}},
            {"sequence": 2, "processor": "EV74", "config_params": {"kernel": "quantization_transform"}},
            {"sequence": 3, "processor": "MLA", "config_params": {}},
            {
                "sequence": 4,
                "processor": "EV74",
                "config_params": {"kernel": "dequantization_transform"},
                "output_nodes": [{"size": size} for size in recipe.OUTPUT_BYTES],
            },
        ],
    }


def _write_mpk(path: Path, manifest: dict) -> None:
    with tarfile.open(path, "w:gz") as stream:
        for name, content in (("model.elf", b"elf"), ("model_mpk.json", json.dumps(manifest).encode())):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            stream.addfile(info, io.BytesIO(content))


@pytest.mark.parametrize("case", ["valid", "two_mla", "host", "inputs", "outputs"])
def test_mpk_audit_requires_one_mla_segment_and_the_declared_interface(
    tmp_path: Path, case: str, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    manifest = _mpk_manifest(recipe)
    plugins = manifest["plugins"]
    if case == "two_mla":
        plugins.insert(3, {"sequence": 3, "processor": "MLA", "config_params": {}})
    elif case == "host":
        plugins.insert(3, {"sequence": 3, "processor": "A65", "config_params": {}})
    elif case == "inputs":
        manifest["input_nodes"].reverse()
        manifest["input_nodes"][0]["name"] = "clip"
    elif case == "outputs":
        plugins[-1]["output_nodes"][0]["size"] = 800
    archive = tmp_path / "model_mpk.tar.gz"
    _write_mpk(archive, manifest)

    if case == "valid":
        recipe.audit_mpk(archive)
    else:
        with pytest.raises(RuntimeError):
            recipe.audit_mpk(archive)


@pytest.mark.parametrize("profile_id", ["w16a16", "w8a8"])
def test_compile_reads_each_declared_build_profile(load_script: Callable[[str], ModuleType], profile_id: str) -> None:
    expected = {"precision": profile_id}
    if profile_id == "w8a8":
        expected |= {"calibration_samples": 20}

    recipe = load_script("compile")

    assert recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID) == expected


def test_compile_rejects_an_undeclared_build_profile(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValidationError, match="unknown build profile: w32a32"):
        recipe.component_parameters(recipe.MODEL_DIR, "w32a32", recipe.COMPONENT_ID)


@pytest.mark.parametrize(
    ("precision", "calibrates", "per_token"), [("w8a8", True, False), ("w8a16", False, True), ("w16a16", False, False)]
)
def test_quantization_calibrates_only_int8_activations(
    load_script: Callable[[str], ModuleType], precision: str, calibrates: bool, per_token: bool
) -> None:
    recipe = load_script("compile")

    recipe._quantization(precision)

    arguments = recipe.QuantizationParams.call_args.kwargs
    calibration = recipe.CalibrationMethod.from_str.return_value if calibrates else recipe.SkipCalibration.return_value
    assert arguments["calibration_method"] is calibration
    assert arguments.get("per_token_quant", False) is per_token


@pytest.mark.parametrize("precision", ["w16a16", "w8a16", "w8a8"])
def test_only_the_int8_build_quantizes_with_calibration_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], precision: str
) -> None:
    recipe = load_script("compile")
    parameters = {"precision": precision}
    if precision == "w8a8":
        parameters |= {"calibration_samples": 2}
    requested = []
    monkeypatch.setattr(recipe, "component_parameters", lambda model_dir, profile_id, component_id: parameters)
    monkeypatch.setattr(
        recipe, "calibration_clips", lambda dataset, count: requested.append(count) or np.zeros((count, 32, 1, 1, 3))
    )

    with pytest.raises(RuntimeError, match="expected one MPK"):
        recipe.compile_model(
            tmp_path / "cut.onnx", tmp_path / "build", tmp_path / "out", precision, tmp_path / "cal.tgz"
        )

    data = recipe.load_model.return_value.quantize.call_args.args[0]
    if precision == "w8a8":
        assert requested == [2] and data is recipe.convert_data_generator_to_iterable.return_value
    else:
        assert requested == [] and data is None


def test_pathway_inputs_give_the_stacked_slow_frames_and_the_stacked_clip(
    monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    monkeypatch.setattr(recipe, "InputName", str)
    clips = np.arange(2 * 32, dtype=np.float32).reshape(2, 32, 1, 1, 1)

    inputs = recipe.pathway_inputs(clips)

    assert list(inputs) == ["slow", "fast"]
    assert (inputs["slow"].shape, inputs["fast"].shape) == ((2, 4, 1, 1), (2, 32, 1, 1))
    assert inputs["slow"][1].ravel().tolist() == [32, 42, 52, 63]
    assert inputs["fast"].ravel().tolist() == clips.ravel().tolist()


def test_fidelity_compares_the_cut_graphs_logits_with_the_quantized_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    pytest.importorskip("onnxruntime")
    recipe = load_script("compile")
    surgery = load_script("surgery")
    monkeypatch.setattr(recipe, "InputName", str)
    source = tmp_path / "model.onnx"
    onnx.save(_source_graph(surgery), source)
    graph = surgery.prepare_model(source, tmp_path / "graphs")
    clip = np.random.default_rng(9).standard_normal((32, 224, 224, 3)).astype(np.float32)

    class Quantized:
        """Returns the logits of the stacked channels-last inputs, with the compiler's extra unit dimensions."""

        def execute(self, inputs: dict[str, np.ndarray], use_jax: bool) -> list[np.ndarray]:
            assert (inputs["slow"].shape, inputs["fast"].shape) == ((1, 4 * 224, 224, 3), (1, 32 * 224, 224, 3))
            means = np.concatenate([inputs["slow"].mean(axis=(1, 2)), inputs["fast"].mean(axis=(1, 2))], 1)
            weights = {tensor.name: onnx.numpy_helper.to_array(tensor) for tensor in onnx.load(graph).graph.initializer}
            return [(means @ weights["weight"] + weights["bias"]).reshape(1, 1, CLASSES, 1)]

    (compared,) = recipe.compare_with_graph(graph, Quantized(), [clip])

    expected, actual = compared["logits"]
    assert expected.shape == actual.shape == (1, CLASSES)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


def test_fidelity_samples_are_the_declared_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    selections = []
    monkeypatch.setattr(
        recipe, "seeded_names", lambda dataset, seed, offset, count: selections.append((seed, offset, count)) or ["a"]
    )
    monkeypatch.setattr(recipe, "read_clips", lambda dataset, names: [f"clip {name}" for name in names])

    samples = recipe.fidelity_samples(tmp_path)

    assert selections == [(42, 20, 3)]
    assert samples == ["clip a"]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--compile-invocation", "model"], "a build profile compiles in one invocation named after it"),
        (["--compile-invocation", "w16a16"], "pass --fidelity-dataset"),
    ],
)
def test_compile_main_rejects_an_unknown_invocation_or_missing_fidelity_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    load_script: Callable[[str], ModuleType],
    arguments: list[str],
    message: str,
) -> None:
    recipe = load_script("compile")
    source = tmp_path / "model.onnx"
    source.touch()
    monkeypatch.setattr(
        sys,
        "argv",
        ["compile.py", "--model", str(source), "--output-dir", str(tmp_path / "out"), "--build-profile", "w16a16"]
        + arguments,
    )

    with pytest.raises(SystemExit) as stopped:
        recipe.main()

    assert stopped.value.code == 2
    assert message in capsys.readouterr().err


def test_compiled_build_holds_its_mpk_and_fidelity_report(
    compiled: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    (archive,) = (compiled / recipe.COMPONENT_ID).glob("*_mpk.tar.gz")

    recipe.audit_mpk(archive)

    report = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))
    assert [metric["name"] for metric in report["metrics"]] == ["logits"]
