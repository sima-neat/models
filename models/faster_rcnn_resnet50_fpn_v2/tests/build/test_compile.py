"""Host checks of calibration, quantization settings, the MPK audit and the two compile phases."""

from __future__ import annotations

import io
import json
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.fetch import sha256_file

COMPONENTS = ("backbone", "box_head")


def write_mpk(path: Path, manifest: dict, *names: str) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        members = {"model_mpk.json": json.dumps(manifest).encode(), "model.elf": b"", **dict.fromkeys(names, b"")}
        for name, content in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


def mpk_manifest(component: str) -> dict:
    """One MLA segment with the component's float32 byte sizes, written out so a changed constant fails."""
    inputs = {"backbone": ("image", 3 * 800 * 1344 * 4), "box_head": ("regions", 256 * 200 * 96 * 4)}
    outputs = {"backbone": [271 * 89523 * 4], "box_head": [91 * 300 * 4, 364 * 300 * 4]}
    name, size = inputs[component]
    return {
        "input_nodes": [{"name": name, "size": size}],
        "plugins": [
            {
                "sequence": 3,
                "processor": "EV74",
                "config_params": {"kernel": "dequantization_transform"},
                "output_nodes": [{"size": size} for size in outputs[component]],
            },
            {"sequence": 1, "processor": "EV74", "config_params": {"kernel": "quantization_transform"}},
            {"sequence": 2, "processor": "MLA", "config_params": {}},
        ],
    }


@pytest.mark.parametrize("component", COMPONENTS)
def test_audit_accepts_one_mla_segment_with_the_declared_interface(
    tmp_path: Path, component: str, load_script: Callable[[str], ModuleType]
) -> None:
    load_script("compile").audit_mpk(write_mpk(tmp_path / "a_mpk.tar.gz", mpk_manifest(component)), component)


@pytest.mark.parametrize("component", COMPONENTS)
@pytest.mark.parametrize("case", ["two_mla", "host_step", "host_library", "input", "output"])
def test_audit_rejects_a_split_model_and_a_changed_interface(
    tmp_path: Path, case: str, component: str, load_script: Callable[[str], ModuleType]
) -> None:
    manifest, names = mpk_manifest(component), []
    if case == "two_mla":
        manifest["plugins"].append({"sequence": 0, "processor": "MLA"})
    elif case == "host_step":
        manifest["plugins"].append({"sequence": 0, "processor": "A65"})
    elif case == "host_library":
        names.append("lib/host.so.1")
    elif case == "input":
        manifest["input_nodes"][0]["size"] += 4
    else:
        manifest["plugins"][0]["output_nodes"][-1]["size"] += 4

    with pytest.raises(ValueError, match="Unexpected" if case in {"input", "output"} else "in one MLA segment"):
        load_script("compile").audit_mpk(write_mpk(tmp_path / "a_mpk.tar.gz", manifest, *names), component)


def test_audit_accepts_the_steps_of_a_compiled_mpk(load_script: Callable[[str], ModuleType]) -> None:
    # MNIST FC's w16a16 build, whose 10 output channels the MLA pads to 16.
    padded = {"begin": [0, 0, 0, 0], "end": [1, 1, 1, 10], "input_shape": [1, 1, 1, 16], "output_shape": [1, 1, 1, 10]}
    steps = [("cast_transform", {}), None, ("slice_transform", padded), ("cast_transform", {})]
    plugins = [
        {"processor": "EV74", "config_params": {"kernel": step[0], "params": step[1]}}
        if step
        else {"processor": "MLA", "config_params": {}}
        for step in steps
    ]
    helpers = load_script("compile").audit_mpk.__globals__

    helpers["check_host_steps"](plugins, "backbone")
    for change in ({"begin": [0, 0, 0, 6], "end": [1, 1, 1, 16]}, {"input_shape": [1, 1, 2, 16]}):
        plugins[2]["config_params"]["params"] = padded | change
        with pytest.raises(ValueError, match="drop only channels"):
            helpers["check_host_steps"](plugins, "backbone")


def test_audit_rejects_a_step_that_reorders_raw_values(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    manifest = mpk_manifest("backbone")
    manifest["plugins"][1]["config_params"]["kernel"] = "tessellation_transform"

    with pytest.raises(ValueError, match="tessellation_transform"):
        load_script("compile").audit_mpk(write_mpk(tmp_path / "a_mpk.tar.gz", manifest), "backbone")


def write_dataset(root: Path, cv2: ModuleType) -> Path:
    """Six calibration images, each filled with its number, beside validation images that must never calibrate."""
    for split, offset in (("cal2017", 0), ("val2017", 100)):
        (root / split).mkdir(parents=True)
        for index in range(6):
            pixels = np.full((40, 60, 3), index + offset, np.uint8)
            assert cv2.imwrite(str(root / split / f"{index}.webp"), pixels, [cv2.IMWRITE_WEBP_QUALITY, 101])
    return root


def test_calibration_draws_a_seeded_sample_from_cal2017_only(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    cv2 = pytest.importorskip("cv2")
    calibration = load_script("calibration")
    dataset = write_dataset(tmp_path / "coco", cv2)

    batch = calibration.prepare_calibration_data(dataset, 4)

    assert batch.shape == (4, 800, 1344, 3) and batch.dtype == np.float32
    values = batch[:, 0, 0] * calibration.STD + calibration.MEAN
    np.testing.assert_allclose(values * 255, np.repeat([[5], [0], [4], [2]], 3, axis=1), atol=1e-3)
    with pytest.raises(ValueError, match="cannot select 7 calibration images from 6"):
        calibration.prepare_calibration_data(dataset, 7)


@pytest.mark.parametrize(
    ("height", "width", "picture", "resized"),
    [
        (480, 640, (1066.67, 800), (1067, 800)),
        (720, 1280, (1344, 756), (1344, 756)),
        (640, 480, (600, 800), (600, 800)),
        # Neat rounds 1199.06, 1196.26 and 755.33 to the nearest pixel for a top-left letterbox, not up.
        (427, 640, (1199.06, 800), (1199, 800)),
        (428, 640, (1196.26, 800), (1196, 800)),
        (281, 500, (1344, 755.33), (1344, 755)),
        # A half rounds up.
        (640, 402, (502.5, 800), (503, 800)),
    ],
)
def test_preprocessing_keeps_the_picture_in_the_top_left_corner(
    height: int,
    width: int,
    picture: tuple[float, float],
    resized: tuple[int, int],
    load_script: Callable[[str], ModuleType],
) -> None:
    pytest.importorskip("cv2")
    calibration = load_script("calibration")

    image, size = calibration.preprocess_image(np.full((height, width, 3), 200, np.uint8))

    pixels = np.rint((image * calibration.STD + calibration.MEAN) * 255)
    columns, rows = resized
    assert size == pytest.approx(picture, abs=0.01)
    assert (pixels[:rows, :columns] == 200).all()
    assert (pixels[rows:] == 114).all() and (pixels[:, columns:] == 114).all()


def test_the_box_head_calibrates_on_regions_of_the_calibration_images(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    cv2 = pytest.importorskip("cv2")
    calibration = load_script("calibration")
    dataset = write_dataset(tmp_path / "coco", cv2)
    # Constant features pool to the same constant in every region.
    cells = np.zeros((1, 271, 1, 89523), np.float32)
    cells[:, :256] = 3
    seen = []

    def backbone(image: np.ndarray) -> np.ndarray:
        seen.append(image.shape)
        return cells

    grids = calibration.region_grids(dataset, 2, backbone)

    assert seen == [(1, 3, 800, 1344)] * 2
    assert grids.shape == (2, 200, 96, 256)
    regions = grids[0].reshape(25, 8, 12, 8, 256).transpose(0, 2, 1, 3, 4)
    np.testing.assert_allclose(regions[0, 0, :7, :7], 3, rtol=1e-6)
    assert not regions[:, :, 7].any() and not regions[:, :, :, 7].any()


def test_calibration_rejects_values_the_compiler_would_accept(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")

    calibration.check_calibration([np.ones(3, np.float32)])
    for sample in (np.ones(3), np.array([1, np.nan], np.float32)):
        with pytest.raises(ValueError, match="finite float32"):
            calibration.check_calibration([sample])


def test_quantization_settings_follow_the_precision(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    defines = MagicMock()
    defines.QuantizationParams = lambda **settings: settings
    monkeypatch.setitem(sys.modules, "afe.apis.defines", defines)
    quantize = load_script("quantize")

    int8 = quantize.quantization_config({"precision": "w8a8", "calibration_bins": 2048})
    mixed = quantize.quantization_config({"precision": "w8a16"})
    bf16 = quantize.quantization_config({"precision": "w16a16"})

    defines.HistogramMSEMethod.assert_called_once_with(2048)
    assert int8["calibration_method"] is defines.HistogramMSEMethod.return_value
    assert int8["activation_quantization_scheme"] is defines.quantization_scheme.return_value
    assert mixed["calibration_method"] is defines.SkipCalibration.return_value
    assert mixed["activation_quantization_scheme"] is defines.bfloat16_scheme.return_value
    assert mixed["per_token_quant"] and "per_token_quant" not in bf16
    assert mixed["weight_quantization_scheme"] is defines.quantization_scheme.return_value
    assert bf16["weight_quantization_scheme"] is defines.bfloat16_scheme.return_value
    assert bf16["calibration_method"] is defines.SkipCalibration.return_value
    assert bf16["activation_quantization_scheme"] is defines.bfloat16_scheme.return_value
    with pytest.raises(ValueError, match="w4a8"):
        quantize.quantization_config({"precision": "w4a8"})


@pytest.mark.parametrize("name", ["calibration", "quantize", "surgery"])
def test_build_modules_load_without_the_model_compiler(
    name: str, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    for module in [name for name in sys.modules if name.partition(".")[0] in {"afe", "sima_utils"}]:
        monkeypatch.setitem(sys.modules, module, None)

    load_script(name)


def test_a_calibrated_profile_requires_a_dataset(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    compiler = load_script("compile")

    with pytest.raises(ValueError, match="w8a8 requires --dataset"):
        compiler.compile_model(tmp_path / "a.onnx", tmp_path / "b.onnx", "w8a8", None, tmp_path / "out")


@pytest.mark.parametrize("profile", ["w8a8", "w8a16", "w16a16"])
def test_each_component_compiles_in_its_own_process_with_its_own_data(
    profile: str, tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    compiler = load_script("compile")
    graphs = {component: tmp_path / f"{component}.onnx" for component in COMPONENTS}
    for component, graph in graphs.items():
        graph.write_text(component)
    phases, compiled = [], []

    def run(target: Callable, **arguments: object) -> None:
        phases.append(target.__name__)
        target(**arguments)

    def compile_component(graph: Path, name: str, parameters: dict, samples: dict | None, build_dir: Path) -> None:
        compiled.append((graph, name, parameters["precision"], samples))
        build_dir.mkdir()
        write_mpk(build_dir / f"{name}_mpk.tar.gz", mpk_manifest(build_dir.name))

    monkeypatch.setattr(compiler, "run_in_subprocess", run)
    monkeypatch.setattr(compiler, "compile_component", compile_component)
    monkeypatch.setattr(compiler, "open_session", MagicMock())
    monkeypatch.setattr(compiler, "prepare_calibration_data", lambda dataset, count: ("images", dataset, count))
    monkeypatch.setattr(compiler, "region_grids", lambda dataset, count, backbone: ("regions", dataset, count))

    dataset = tmp_path / "cal.tgz" if profile == "w8a8" else None
    archives = compiler.compile_model(graphs["backbone"], graphs["box_head"], profile, dataset, tmp_path / "out")

    assert phases == ["compile_backbone", "compile_box_head"]
    calibrated = profile == "w8a8"
    prefix = f"faster_rcnn_resnet50_fpn_v2_{profile}"
    assert compiled == [
        (graphs["backbone"], f"{prefix}_backbone", profile, {"image": ("images", dataset, 20)} if calibrated else None),
        (
            graphs["box_head"],
            f"{prefix}_box_head",
            profile,
            {"regions": ("regions", dataset, 20)} if calibrated else None,
        ),
    ]
    receipt = json.loads((tmp_path / "out" / "compile-outputs.json").read_text())
    assert (receipt["build_profile_id"], receipt["compile_invocation_id"]) == (profile, profile)
    for component, output, derived in zip(COMPONENTS, receipt["outputs"], receipt["derived_graphs"], strict=True):
        assert tmp_path / "out" / output["mpk_path"] == archives[component]
        assert output["mpk_sha256"] == sha256_file(archives[component])[0]
        assert derived == {"component_id": component, "sha256": sha256_file(graphs[component])[0]}


def test_compiled_build_passes_the_audit(compiled: Path, load_script: Callable[[str], ModuleType]) -> None:
    compiler = load_script("compile")
    receipt = json.loads((compiled / "compile-outputs.json").read_text())

    assert [output["component_id"] for output in receipt["outputs"]] == list(COMPONENTS)
    for output in receipt["outputs"]:
        archive = compiled / output["mpk_path"]
        assert sha256_file(archive)[0] == output["mpk_sha256"]
        compiler.audit_mpk(archive, output["component_id"])
