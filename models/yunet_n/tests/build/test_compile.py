from __future__ import annotations

import json
import random
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import onnx
import pytest
from model_registry.errors import ValidationError


def test_surgery_exposes_the_head_maps_and_keeps_upstream_outputs_exactly(
    tmp_path: Path, load_script: Callable[[str], ModuleType], yunet_like: Callable[..., Path]
) -> None:
    ort = pytest.importorskip("onnxruntime")
    surgery = load_script("surgery")
    source = yunet_like(tmp_path / "yunet.onnx", surgery.HEADS, surgery.STRIDES)

    cut = surgery.prepare_model(source, tmp_path / "graphs")

    graph = onnx.load(cut).graph
    assert {node.op_type for node in graph.node} == {"Conv", "Sigmoid"}
    assert {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in graph.output} == (
        surgery.OUTPUT_SHAPES
    )
    image = np.random.RandomState(1).uniform(0, 255, (1, 3, 640, 640)).astype(np.float32)
    upstream = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    heads = ort.InferenceSession(str(cut), providers=["CPUExecutionProvider"])
    expected = dict(zip([value.name for value in upstream.get_outputs()], upstream.run(None, {"input": image})))
    actual = dict(zip([value.name for value in heads.get_outputs()], heads.run(None, {"input": image})))
    for name in surgery.OUTPUTS:
        channels = surgery.HEADS[name.split("_")[0]]
        np.testing.assert_array_equal(actual[name].transpose(0, 2, 3, 1).reshape(1, -1, channels), expected[name])


def test_surgery_rejects_a_head_that_does_not_flatten_channels_last(
    tmp_path: Path, load_script: Callable[[str], ModuleType], yunet_like: Callable[..., Path]
) -> None:
    surgery = load_script("surgery")
    source = yunet_like(tmp_path / "yunet.onnx", surgery.HEADS, surgery.STRIDES, broken="kps_32")

    with pytest.raises(ValueError, match="kps_32's Transpose permutes"):
        surgery.prepare_model(source, tmp_path / "graphs")


@pytest.mark.parametrize(
    ("width", "height", "expected"), [(1024, 768, (640, 480, 0, 80)), (300, 401, (479, 640, 80, 0))]
)
def test_letterbox_centres_the_image_and_pads_with_zeros(
    load_script: Callable[[str], ModuleType],
    png: Callable[..., bytes],
    width: int,
    height: int,
    expected: tuple[int, int, int, int],
) -> None:
    calibration = load_script("calibration")
    resized_width, resized_height, left, top = expected

    image = calibration.preprocess_image(png(width, height, (120, 80, 40)))

    assert (image.shape, image.dtype) == ((640, 640, 3), np.float32)
    # BGR pixel values in [0, 255], unnormalized: the PNG's RGB (120, 80, 40) colour comes back in BGR order.
    np.testing.assert_array_equal(image[top + resized_height // 2, left + resized_width // 2], [40, 80, 120])
    assert (image[:top] == 0).all() and (image[:, :left] == 0).all()
    assert (image[top + resized_height :] == 0).all() and (image[:, left + resized_width :] == 0).all()


def test_calibration_and_fidelity_draw_disjoint_training_images(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
    png: Callable[..., bytes],
    write_archive: Callable[[Path, dict[str, bytes]], Path],
) -> None:
    calibration = load_script("calibration")
    names = [f"wider-face-cal/WIDER_train/images/0--Parade/0_Parade_{index}.jpg" for index in range(10)]
    files = {name: png(64, 48) for name in names}
    files["wider-face-cal/WIDER_val/images/0--Parade/0_Parade_val.jpg"] = png(64, 48)
    archive = write_archive(tmp_path / "wider.tgz", files)
    expected = sorted(names)
    random.Random(42).shuffle(expected)

    assert calibration.calibration_names(archive, 4) == expected[:4]
    assert calibration.fidelity_names(archive, 42, 4, 3) == expected[4:7]
    assert calibration.calibration_images(archive, 4).shape == (4, 640, 640, 3)
    with pytest.raises(ValueError, match="cannot select 11 calibration images from 10"):
        calibration.calibration_names(archive, 11)
    with pytest.raises(ValueError, match="needs 11 images"):
        calibration.fidelity_names(archive, 42, 8, 3)


@pytest.mark.parametrize("profile_id", ["w16a16", "w8a8"])
def test_compile_reads_each_declared_build_profile(load_script: Callable[[str], ModuleType], profile_id: str) -> None:
    recipe = load_script("compile")

    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)

    assert parameters["precision"] == profile_id
    if profile_id == "w8a8":
        assert (parameters["calibration_bins"], parameters["calibration_samples"]) == (2048, 20)


def test_compile_rejects_an_undeclared_build_profile(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValidationError, match="unknown build profile: w8a16"):
        recipe.component_parameters(recipe.MODEL_DIR, "w8a16", recipe.COMPONENT_ID)


def test_fidelity_images_must_follow_every_calibration_image(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")

    recipe.check_fidelity_selection({"seed": 42, "offset": 100})
    with pytest.raises(ValueError, match="seed 7, but calibration uses 42"):
        recipe.check_fidelity_selection({"seed": 7, "offset": 100})
    with pytest.raises(ValueError, match="inside the first 20 calibration images"):
        recipe.check_fidelity_selection({"seed": 42, "offset": 19})


@pytest.mark.parametrize(("precision", "calibrates"), [("w8a8", True), ("w16a16", False)])
def test_quantization_calibrates_only_int8_activations(
    load_script: Callable[[str], ModuleType], precision: str, calibrates: bool
) -> None:
    recipe = load_script("compile")

    recipe._quantization(precision, 2048 if calibrates else None)

    arguments = recipe.QuantizationParams.call_args.kwargs
    calibration = recipe.HistogramMSEMethod.return_value if calibrates else recipe.SkipCalibration.return_value
    assert arguments["calibration_method"] is calibration
    if calibrates:
        recipe.HistogramMSEMethod.assert_called_once_with(2048)
        assert arguments["biascorr_type"] is recipe.BiasCorrectionType.REGULAR


@pytest.mark.parametrize("precision", ["w16a16", "w8a8"])
def test_only_the_int8_build_quantizes_with_calibration_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], precision: str
) -> None:
    recipe = load_script("compile")
    parameters = {"precision": precision}
    if precision == "w8a8":
        parameters |= {"calibration_bins": 2048, "calibration_samples": 2}
    drawn = []

    def images(dataset: Path, count: int) -> np.ndarray:
        drawn.append(count)
        return np.zeros((count, 4, 4, 3), np.float32)

    monkeypatch.setattr(recipe, "component_parameters", lambda model_dir, profile_id, component_id: parameters)
    monkeypatch.setattr(recipe, "calibration_images", images)
    monkeypatch.setattr(recipe, "prepare_model", lambda source, output_dir: output_dir / "heads.onnx")

    with pytest.raises(RuntimeError, match="expected one MPK"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", precision, tmp_path / "wider.tgz")

    data = recipe.load_model.return_value.quantize.call_args.kwargs["calibration_data"]
    if precision == "w8a8":
        assert drawn == [2]
        assert data is recipe.convert_data_generator_to_iterable.return_value
    else:
        assert drawn == []
        assert data is None


@pytest.mark.parametrize("case", ["valid", "two_mla", "host", "shared_object", "reordered", "input"])
def test_mpk_audit_requires_one_mla_segment_and_the_declared_interface(
    tmp_path: Path,
    case: str,
    load_script: Callable[[str], ModuleType],
    write_archive: Callable[[Path, dict[str, bytes]], Path],
    yunet_mpk_manifest: Callable[[ModuleType], dict],
) -> None:
    recipe = load_script("compile")
    manifest = yunet_mpk_manifest(recipe)
    plugins = manifest["plugins"]
    if case == "two_mla":
        plugins.insert(2, {"sequence": 2, "processor": "MLA"})
    elif case == "host":
        plugins.insert(2, {"sequence": 2, "processor": "A65"})
    elif case == "reordered":
        # cls_8 and kps_8 swapped: the sizes no longer follow the 12 heads' order.
        outputs = plugins[-1]["output_nodes"]
        outputs[0], outputs[9] = outputs[9], outputs[0]
    elif case == "input":
        manifest["input_nodes"][0]["name"] = "images"
    files = {"model.elf": b"elf", "model_mpk.json": json.dumps(manifest).encode()}
    if case == "shared_object":
        files["libhost.so"] = b""
    archive = write_archive(tmp_path / "model_mpk.tar.gz", files)

    if case == "valid":
        recipe.audit_mpk(archive)
    else:
        with pytest.raises(RuntimeError):
            recipe.audit_mpk(archive)


@pytest.mark.parametrize("layout", ["channels_last", "channels_first"])
def test_head_maps_return_to_the_upstream_layout(load_script: Callable[[str], ModuleType], layout: str) -> None:
    recipe = load_script("compile")
    upstream = np.arange(1600 * 4, dtype=np.float64).reshape(1, 1600, 4)
    nhwc = upstream.reshape(1, 40, 40, 4)
    value = nhwc if layout == "channels_last" else nhwc.transpose(0, 3, 1, 2)

    np.testing.assert_array_equal(recipe._flatten("bbox_16", value), upstream)
    with pytest.raises(RuntimeError, match="unexpected bbox_16 shape"):
        recipe._flatten("bbox_16", value[..., :2])


def test_fidelity_pairs_each_head_map_with_the_upstream_onnx_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    fidelity = recipe.load_metadata(recipe.MODEL_DIR)["numerical_fidelity"]
    images = {"WIDER_train/a.jpg": 1.0, "WIDER_train/b.jpg": 2.0}
    onnx_inputs = []
    # The upstream ONNX lists its outputs in its own order, so the pairs are matched by name.
    upstream_order = list(reversed(recipe.OUTPUTS))

    class Session:
        def __init__(self, path: str, providers: list[str]) -> None:
            pass

        def get_outputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name=name) for name in upstream_order]

        def run(self, outputs: None, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            onnx_inputs.append(feeds[recipe.INPUT].shape)
            value = feeds[recipe.INPUT][0, 0, 0, 0]
            return [np.full(recipe.SOURCE_OUTPUT_SHAPES[name], value, np.float32) for name in upstream_order]

    def channels_last(name: str, value: float) -> np.ndarray:
        batch, channels, height, width = recipe.OUTPUT_SHAPES[name]
        # The compiler returns each head map channels-last. kps_32 comes back 1 too high.
        return np.full((batch, height, width, channels), value + (name == "kps_32"), np.float32)

    candidate = MagicMock()
    candidate.execute.side_effect = [
        [channels_last(name, value) for name in recipe.OUTPUTS] for value in images.values()
    ]
    monkeypatch.setattr(recipe, "fidelity_names", lambda dataset, seed, offset, samples: list(images))
    monkeypatch.setattr(recipe, "read_images", lambda dataset, names: dict(images))
    monkeypatch.setattr(recipe, "preprocess_image", lambda value: np.full((640, 640, 3), value, np.float32))
    monkeypatch.setattr(recipe, "ort", MagicMock(InferenceSession=Session))

    compared = recipe.measure_fidelity(tmp_path / "model.onnx", candidate, tmp_path / "wider", fidelity)

    assert onnx_inputs == [(1, 3, 640, 640)] * 2
    assert [list(pairs) for pairs in compared] == [fidelity["outputs"]] * 2
    for value, pairs in zip(images.values(), compared, strict=True):
        for name, (expected, actual) in pairs.items():
            assert expected.shape == actual.shape == tuple(recipe.SOURCE_OUTPUT_SHAPES[name])
            np.testing.assert_array_equal(actual - expected, 1.0 if name == "kps_32" else 0.0)
            assert (expected == value).all()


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
