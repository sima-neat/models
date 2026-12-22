from __future__ import annotations

import io
import json
import random
import re
import sys
import tarfile
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
from model_registry.model import load_model as load_metadata
from model_utils.compile import audit_float32_single_mla_mpk
from onnx import helper, numpy_helper

# The last EV74 step of each package: a dequantization after INT8 activations, a cast after BF16 ones.
OUTPUT_KERNELS = {
    "w16a16": "cast_transform",
    "w8a8_mixed": "dequantization_transform",
    "w8a16": "cast_transform",
}


def _image(width: int, height: int, colour: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    import cv2

    image = np.zeros((height, width, 3), np.uint8)
    image[:] = colour[::-1]  # OpenCV writes BGR.
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def _write_archive(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


def test_preprocessing_resizes_to_392x518_and_normalizes_with_imagenet_statistics(
    load_script: Callable[[str], ModuleType],
) -> None:
    calibration = load_script("calibration")

    result = calibration.preprocess_image(_image(640, 480))

    assert (calibration.HEIGHT, calibration.WIDTH) == (392, 518)
    assert calibration.HEIGHT % 14 == 0 and calibration.WIDTH % 14 == 0
    assert result.shape == (392, 518, 3) and result.dtype == np.float32
    red = (np.asarray([1, 0, 0], np.float32) - calibration.MEAN) / calibration.STD
    np.testing.assert_allclose(result[196, 259], red, atol=1e-5)


def test_preprocessing_clamps_the_bicubic_overshoot_to_the_pixel_range(
    load_script: Callable[[str], ModuleType],
) -> None:
    import cv2

    calibration = load_script("calibration")
    # Black and white stripes, enlarged: bicubic resizing overshoots both ends at every edge.
    stripes = np.zeros((96, 128, 3), np.uint8)
    stripes[:, ::16] = stripes[:, 1::16] = 255
    ok, encoded = cv2.imencode(".png", stripes)
    raw = cv2.resize(stripes / np.float32(255), (518, 392), interpolation=cv2.INTER_CUBIC)

    result = calibration.preprocess_image(encoded.tobytes())

    assert ok and raw.min() < -0.01 and raw.max() > 1.01
    pixels = result * calibration.STD + calibration.MEAN
    np.testing.assert_allclose(pixels, np.clip(raw, 0, 1), atol=1e-6)


def test_calibration_draws_seeded_cal_images_from_the_archive(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    images = {
        f"nyu_depth_v2/cal/rgb_{index:05d}.jpg": _image(64, 48, (index * 40, 0, 0)) for index in (5, 3, 0, 4, 2, 1)
    }
    archive = _write_archive(
        tmp_path / "cal.tgz",
        {
            **images,
            "nyu_depth_v2/test/rgb_00006.jpg": _image(64, 48),
            "nyu_depth_v2/annotations/depth_cal/sync_depth_00002.png": b"depth",
            "nyu_depth_v2/cal.txt": b"00005\n00003\n",
        },
    )

    names = calibration.calibration_names(archive, 4)
    batch = calibration.prepare_calibration_data(archive, 4)

    assert [int(Path(name).stem.removeprefix("rgb_")) for name in names] == [3, 1, 0, 2]
    assert batch.shape == (4, 392, 518, 3)
    # One image per name, in the order drawn.
    red = batch[:, 196, 259, 0] * calibration.STD[0] + calibration.MEAN[0]
    np.testing.assert_allclose(red * 255, [120, 40, 0, 80], atol=0.5)
    with pytest.raises(ValueError, match="cannot take 7 calibration images from 6"):
        calibration.prepare_calibration_data(archive, 7)


def test_fidelity_selection_is_the_declared_seeded_sample(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    names = [f"nyu_depth_v2/test/rgb_{index:05d}.jpg" for index in range(10)]
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    expected = sorted(names)
    random.Random(42).shuffle(expected)

    assert calibration.fidelity_names(tmp_path, 42, 2, 5) == expected[2:7]
    with pytest.raises(ValueError, match="needs 11 images"):
        calibration.fidelity_names(tmp_path, 42, 1, 10)


def test_the_benchmarks_read_the_directory_the_runners_pass(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    """The runners look through the archive's one top-level directory, so the split sits directly under --dataset."""
    accuracy_args = ["--mpk", "model=m.tar.gz", "--dataset", f"nyu-depth-v2-val={tmp_path}", "--output", str(tmp_path)]
    perf_args = ["--mpk", "m.tar.gz", "--dataset", f"nyu-depth-v2-val={tmp_path}", "--output", str(tmp_path)]

    with pytest.raises(SystemExit, match=re.escape(f"{tmp_path} has no images under test/")):
        load_script("accuracy").main(accuracy_args)
    with pytest.raises(SystemExit, match=re.escape(f"{tmp_path} has no rgb_*.jpg images under test/")):
        load_script("performance").main(perf_args)


@pytest.mark.parametrize("profile_id", ["w16a16", "w8a8_mixed", "w8a16"])
def test_compile_reads_each_declared_build_profile(load_script: Callable[[str], ModuleType], profile_id: str) -> None:
    recipe = load_script("compile")
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)

    assert parameters["precision"] == profile_id.removesuffix("_mixed")
    assert parameters["input_shape"] == [1, 3, 392, 518]
    if profile_id == "w8a8_mixed":
        assert parameters["calibration_samples"] == 10
        assert parameters["bf16_regions"] == ["normalization_residual", "attention"]


@pytest.mark.parametrize(
    ("profile_id", "graph"), [("w16a16", "folded"), ("w8a8_mixed", "batched"), ("w8a16", "folded")]
)
def test_each_build_profile_compiles_the_graph_it_compiled_before(
    load_script: Callable[[str], ModuleType], profile_id: str, graph: str
) -> None:
    recipe = load_script("compile")
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)
    graphs = {"folded": Path("model.onnx"), "batched": Path("model_batched.onnx")}

    picked = recipe.graph_for_profile(graphs["folded"], graphs["batched"], parameters.get("bf16_regions", []))

    assert picked == graphs[graph]


def test_compile_rejects_another_input_shape_before_compiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    parameters = recipe.component_parameters(recipe.MODEL_DIR, "w16a16", recipe.COMPONENT_ID)
    parameters["input_shape"] = [1, 3, 518, 686]
    monkeypatch.setattr(recipe, "component_parameters", lambda model_dir, profile_id, component_id: parameters)

    with pytest.raises(ValueError, match="unsupported Depth Anything V2 input shape"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path, "w16a16", None)
    assert not (tmp_path / "model").exists()


@pytest.mark.parametrize("profile_id", ["w16a16", "w8a8_mixed", "w8a16"])
def test_only_int8_activations_need_calibration(load_script, monkeypatch, profile_id):
    quantize = load_script("quantize")
    defines = sys.modules["afe.apis.defines"]
    monkeypatch.setattr(defines, "QuantizationParams", SimpleNamespace)
    monkeypatch.setattr(defines, "bfloat16_scheme", lambda: "bf16")
    monkeypatch.setattr(defines, "quantization_scheme", lambda **kwargs: kwargs)
    monkeypatch.setattr(defines, "SkipCalibration", lambda: "skip")
    monkeypatch.setattr(defines, "MinMaxMethod", lambda: "min-max")
    parameters = quantize.component_parameters(quantize.MODEL_DIR, profile_id, quantize.COMPONENT_ID)

    config = quantize.quantization_config(parameters)

    assert config.calibration_method == ("min-max" if profile_id == "w8a8_mixed" else "skip")
    assert ("calibration_samples" in parameters) == (profile_id == "w8a8_mixed")
    assert config.per_token_quant == (profile_id == "w8a16")
    assert config.activation_quantization_scheme == (
        {"asymmetric": True, "per_channel": False, "bits": 8} if profile_id == "w8a8_mixed" else "bf16"
    )
    assert config.weight_quantization_scheme == (
        "bf16" if profile_id == "w16a16" else {"asymmetric": False, "per_channel": True, "bits": 8}
    )


def test_quantization_rejects_an_undeclared_precision(load_script):
    with pytest.raises(ValueError, match="unsupported precision: w4a8"):
        load_script("quantize").quantization_config({"precision": "w4a8"})


@pytest.mark.parametrize(
    ("profile", "parameters", "message"),
    [
        ("w8a8_mixed", {"precision": "w8a8"}, "mixed token"),
        ("w8a8", {"precision": "w8a8", "bf16_regions": ["attention"]}, "mixed token"),
        ("w16a16_mixed", {"precision": "w16a16", "bf16_regions": ["attention"]}, "W8A8 base precision"),
        ("w8a8_mixed", {"precision": "w8a8", "bf16_regions": ["attention", "attention"]}, "distinct BF16 regions"),
        ("w8a8_mixed", {"precision": "w8a8", "bf16_regions": ["unknown"]}, "distinct BF16 regions"),
    ],
)
def test_mixed_precision_requires_a_matching_profile(load_script, monkeypatch, tmp_path, profile, parameters, message):
    recipe = load_script("compile")
    monkeypatch.setattr(recipe, "component_parameters", lambda model_dir, profile_id, component_id: parameters)
    with pytest.raises(ValueError, match=message):
        recipe.compile_model(tmp_path / "source.onnx", tmp_path, profile, None)
    assert not (tmp_path / "model").exists()


def _boundary_graph() -> onnx.ModelProto:
    """A residual Add read through a layout operation by a compute operation, with the model's input name."""
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Add", ["pixel_values", "pixel_values"], ["residual"], name="residual"),
                helper.make_node("Identity", ["residual"], ["layout"], name="layout"),
                helper.make_node("Relu", ["layout"], ["predicted_depth"], name="head"),
            ],
            "boundary",
            [helper.make_tensor_value_info("pixel_values", onnx.TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("predicted_depth", onnx.TensorProto.FLOAT, [1, 4])],
        )
    )


@pytest.fixture
def boundary_quantize(load_script, monkeypatch) -> ModuleType:
    """quantize.py with the residual Add of _boundary_graph as its one normalization and residual operation."""
    quantize = load_script("quantize")
    monkeypatch.setattr(quantize, "regions", lambda _: {"normalization_residual": {"residual"}, "attention": set()})
    return quantize


@pytest.mark.parametrize("profile_id", ["w8a8_mixed"])
def test_mixed_profile_marks_a_copy_that_keeps_the_interface(boundary_quantize, profile_id):
    model = _boundary_graph()
    source = model.SerializeToString()

    marked = boundary_quantize.apply_mixed_precision(model, profile_id)

    assert model.SerializeToString() == source
    hints = {node.output[0]: node for node in marked.graph.node if node.domain == "ai.sima"}
    assert {name: helper.get_attribute_value(node.attribute[0]) for name, node in hints.items()} == {
        "residual": b"bfloat16",
        "predicted_depth": b"int8",
    }
    assert [value.name for value in marked.graph.input] == ["pixel_values"]
    assert [value.name for value in marked.graph.output] == ["predicted_depth"]


@pytest.mark.parametrize(("profile_id", "graph"), [("w16a16", "folded"), ("w8a8_mixed", "batched")])
def test_compile_model_quantizes_and_compiles_the_profile_graph(
    load_script, boundary_quantize, monkeypatch, tmp_path, profile_id, graph
):
    recipe = load_script("compile")
    source = tmp_path / f"{graph}.onnx"
    onnx.save(_boundary_graph(), source)
    published = source.read_bytes()
    dataset = tmp_path / "nyu.tgz" if profile_id == "w8a8_mixed" else None
    seen = {}

    class Loaded:
        def quantize(self, **options):
            seen["quantize"] = options
            return self

        def compile(self, *, output_path, **options):
            seen["compile"] = options
            # Like AFE, compile creates the output directory it is given.
            Path(output_path).mkdir()
            (Path(output_path) / f"{seen['quantize']['model_name']}_mpk.tar.gz").write_bytes(b"mpk")

    def importer(path, shapes, types):
        seen["importer"] = (shapes, types)
        seen["annotations"] = sum(node.domain == "ai.sima" for node in onnx.load(path).graph.node)
        seen["graph"] = Path(path)
        return "importer"

    monkeypatch.setattr(recipe, "onnx_source", importer)
    monkeypatch.setattr(recipe, "load_model", lambda imported, target: Loaded())
    monkeypatch.setattr(recipe, "quantization_config", lambda parameters: ("config", parameters["precision"]))
    monkeypatch.setattr(recipe, "prepare_calibration_data", lambda path, count: (path, count))
    monkeypatch.setattr(recipe, "InputName", str)
    monkeypatch.setattr(recipe, "DataGenerator", dict)
    monkeypatch.setattr(recipe, "convert_data_generator_to_iterable", lambda generator: generator)
    monkeypatch.setattr(
        recipe, "audit_float32_single_mla_mpk", lambda *args, **kwargs: seen.update(audit=(args, kwargs))
    )
    monkeypatch.setattr(recipe, "region_operations", boundary_quantize.regions)
    monkeypatch.setattr(
        recipe, "require_mixed_precision", lambda model, marks, regions: seen.update(checked=(marks, regions))
    )

    archive, _ = recipe.compile_model(source, tmp_path / "build", profile_id, dataset)

    assert archive == tmp_path / f"build/model/depth_anything_v2_small_392x518_{profile_id}_mpk.tar.gz"
    # The audited MPK, compiled in a temporary directory, is the only file published.
    (audited, *interface), audit_options = seen["audit"]
    assert audited.name == archive.name and audited.parent.name == "mpk"
    assert not audited.exists() and archive.read_bytes() == b"mpk"
    assert interface == [{"pixel_values": (1, 3, 392, 518)}, [recipe.OUTPUT_SHAPE]]
    assert audit_options == {"output_kernel": OUTPUT_KERNELS[profile_id]}
    assert list((tmp_path / "build").rglob("*")) == [archive.parent, archive]
    assert seen["importer"] == ({"pixel_values": (1, 3, 392, 518)}, {"pixel_values": recipe.ScalarType.float32})
    precision = profile_id.removesuffix("_mixed")
    assert seen["quantize"]["quantization_config"] == ("config", precision)
    assert seen["quantize"]["calibration_data"] == (None if dataset is None else {"pixel_values": (dataset, 10)})
    # Only the mixed profile compiles a marked copy; the converted graph stays as published for the fidelity check.
    assert source.read_bytes() == published
    if profile_id == "w8a8_mixed":
        assert seen["graph"] != source and seen["annotations"] == 2
        assert seen["checked"] == (
            {"residual": "bfloat16", "head": "int8"},
            {"normalization_residual": {"residual"}, "attention": set()},
        )
    else:
        assert (seen["graph"], seen["annotations"]) == (source, 0)
        # Unmarked profiles never reach the compiler's internal network.
        assert "checked" not in seen


def _failing_compile(recipe, monkeypatch, tmp_path, stage: str) -> tuple[Path, dict[str, bool]]:
    """compile_model on the unmarked w16a16 profile with AFE stand-ins that fail at stage."""
    source = tmp_path / "model.onnx"
    onnx.save(_boundary_graph(), source)
    calls = {}

    class Loaded:
        def quantize(self, **options):
            return self

        def compile(self, *, output_path, **options):
            calls["compile"] = True
            if stage == "compile":
                raise SystemExit(0)
            Path(output_path).mkdir()
            names = ["a_mpk.tar.gz", "b_mpk.tar.gz"] if stage == "find" else ["model_mpk.tar.gz"]
            for name in names:
                (Path(output_path) / name).write_bytes(b"mpk")

    def audit(*args, **kwargs):
        if stage == "audit":
            raise RuntimeError("MPK output interface mismatch")

    monkeypatch.setattr(recipe, "onnx_source", lambda path, shapes, types: "importer")
    monkeypatch.setattr(recipe, "load_model", lambda imported, target: Loaded())
    monkeypatch.setattr(recipe, "quantization_config", lambda parameters: "config")
    monkeypatch.setattr(recipe, "audit_float32_single_mla_mpk", audit)
    return source, calls


@pytest.mark.parametrize(
    ("stage", "error", "message"),
    [
        ("audit", RuntimeError, "MPK output interface mismatch"),
        ("find", RuntimeError, "expected one MPK"),
        ("compile", RuntimeError, "Model Compiler failed for depth_anything_v2_small_392x518_w16a16"),
    ],
)
def test_a_failed_compile_or_audit_publishes_no_mpk(load_script, monkeypatch, tmp_path, stage, error, message):
    recipe = load_script("compile")
    source, _ = _failing_compile(recipe, monkeypatch, tmp_path, stage)

    with pytest.raises(error, match=message):
        recipe.compile_model(source, tmp_path / "build", "w16a16", None)
    assert list((tmp_path / "build").rglob("*")) == [tmp_path / "build/model"]


@pytest.mark.parametrize("profile_id", ["w8a8_mixed"])
def test_a_mixed_build_that_lost_its_precision_marks_never_compiles(
    load_script, boundary_quantize, monkeypatch, tmp_path, profile_id
):
    recipe = load_script("compile")
    source, calls = _failing_compile(recipe, monkeypatch, tmp_path, "none")
    monkeypatch.setattr(recipe, "region_operations", boundary_quantize.regions)
    monkeypatch.setattr(recipe, "prepare_calibration_data", lambda path, count: "samples")

    def reject(quantized, marks, regions):
        raise RuntimeError("Operations did not quantize at their marked precision")

    monkeypatch.setattr(recipe, "require_mixed_precision", reject)

    with pytest.raises(RuntimeError, match="marked precision"):
        recipe.compile_model(source, tmp_path / "build", profile_id, tmp_path / "nyu.tgz")
    assert "compile" not in calls
    assert list((tmp_path / "build").rglob("*")) == [tmp_path / "build/model"]


@pytest.mark.parametrize("profile_id", ["w8a8_mixed"])
def test_a_mixed_build_without_annotations_never_quantizes(load_script, monkeypatch, tmp_path, profile_id):
    recipe = load_script("compile")
    source, _ = _failing_compile(recipe, monkeypatch, tmp_path, "none")
    monkeypatch.setattr(recipe, "prepare_calibration_data", lambda path, count: "samples")
    monkeypatch.setattr(recipe, "apply_mixed_precision", lambda model, profile_id: onnx.ModelProto())
    monkeypatch.setattr(recipe, "load_model", lambda imported, target: pytest.fail("quantized an unmarked graph"))

    with pytest.raises(RuntimeError, match="apply_mixed_precision marked none"):
        recipe.compile_model(source, tmp_path / "build", profile_id, tmp_path / "nyu.tgz")


class _Precision(Enum):
    # AFE's QuantizationPrecision values, for checks that run without the Model Compiler.
    INT_8 = "int8"
    BFLOAT_16 = "bfloat16"


def _quantized(*nodes: tuple[str, Any, list[str]]) -> Any:
    """A quantized model whose network yields a segment without a configuration, then each (name, precision,
    sources) operation."""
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


# Source names from the converted model_batched.onnx: a residual Add, attention's Softmax, and the INT8 readers marking
# the end of each region, the next block's LayerNorm statistics and the attention output projection.
MARKS = {
    "/blocks.0/Add": "bfloat16",
    "/blocks.0/attn/Softmax": "bfloat16",
    "/blocks.0/norm2/ReduceMean": "int8",
    "/blocks.0/attn/proj/Add/batched/MatMul": "int8",
}
REGION_SOURCES = {"normalization_residual": {"/blocks.0/Add"}, "attention": {"/blocks.0/attn/Softmax"}}


def test_precision_check_accepts_each_region_kept_at_its_marked_precision(load_script, monkeypatch):
    quantize = load_script("quantize")
    monkeypatch.setitem(sys.modules, "afe.core.configs", SimpleNamespace(QuantizationPrecision=_Precision))
    int8, bf16 = _Precision.INT_8, _Precision.BFLOAT_16
    quantized = _quantized(
        ("residual", bf16, ["/blocks.0/Add"]),
        ("softmax", bf16, ["/blocks.0/attn/Softmax"]),
        # AFE fused the last operation of a region with the INT8 operation reading it; either precision is consistent.
        ("statistics", int8, ["/blocks.0/Add", "/blocks.0/norm2/ReduceMean"]),
        ("projection", int8, ["/blocks.0/attn/proj/Add/batched/MatMul"]),
        # Unmarked operations and those without a precision of their own (None, or AFE's EmptyValue) are not checked.
        ("layer_scale", bf16, ["/blocks.0/ls1/Mul"]),
        ("reshape", None, ["/blocks.0/attn/proj/Add/batched/MatMul"]),
        ("transpose", SimpleNamespace(empty=""), ["/blocks.0/attn/Softmax"]),
    )

    quantize.require_mixed_precision(quantized, MARKS, REGION_SOURCES)


def test_precision_check_names_each_operation_off_its_mark(load_script, monkeypatch):
    quantize = load_script("quantize")
    monkeypatch.setitem(sys.modules, "afe.core.configs", SimpleNamespace(QuantizationPrecision=_Precision))
    int8, bf16 = _Precision.INT_8, _Precision.BFLOAT_16
    # AFE requantized the softmax INT8 and kept the learned projection reading attention BF16.
    quantized = _quantized(
        ("residual", bf16, ["/blocks.0/Add"]),
        ("softmax", int8, ["/blocks.0/attn/Softmax"]),
        ("projection", bf16, ["/blocks.0/attn/proj/Add/batched/MatMul"]),
    )

    with pytest.raises(RuntimeError, match="marked precision") as failed:
        quantize.require_mixed_precision(quantized, MARKS, REGION_SOURCES)

    assert str(failed.value).splitlines()[1:] == [
        "softmax (Op): int8, expected ['bfloat16'] from ['/blocks.0/attn/Softmax']",
        "projection (Op): bfloat16, expected ['int8'] from ['/blocks.0/attn/proj/Add/batched/MatMul']",
    ]


@pytest.mark.parametrize(
    ("nodes", "missing"),
    [
        # AFE names none of the marked source operations.
        ([("residual", "bfloat16", ["renamed"])], "['attention', 'normalization_residual']"),
        # Attention ran BF16 only fused with its INT8 reader, which does not show the region stayed BF16.
        (
            [
                ("residual", "bfloat16", ["/blocks.0/Add"]),
                ("fused", "bfloat16", ["/blocks.0/attn/Softmax", "/blocks.0/attn/proj/Add/batched/MatMul"]),
            ],
            "['attention']",
        ),
        # Only the INT8 boundaries matched.
        (
            [
                ("statistics", "int8", ["/blocks.0/norm2/ReduceMean"]),
                ("projection", "int8", ["/blocks.0/attn/proj/Add/batched/MatMul"]),
            ],
            "['attention', 'normalization_residual']",
        ),
    ],
)
def test_precision_check_fails_when_a_region_kept_nothing_bf16(load_script, monkeypatch, nodes, missing):
    quantize = load_script("quantize")
    monkeypatch.setitem(sys.modules, "afe.core.configs", SimpleNamespace(QuantizationPrecision=_Precision))
    quantized = _quantized(*((name, _Precision(precision), sources) for name, precision, sources in nodes))

    with pytest.raises(RuntimeError, match=re.escape(f"no quantized operation of BF16 regions {missing} kept BF16")):
        quantize.require_mixed_precision(quantized, MARKS, REGION_SOURCES)


@pytest.mark.parametrize("profile_id", ["w8a8_mixed"])
def test_calibrated_profile_requires_a_dataset(load_script, tmp_path, profile_id):
    recipe = load_script("compile")

    with pytest.raises(ValueError, match="w8a8_mixed requires --dataset"):
        recipe.compile_model(tmp_path / "model_batched.onnx", tmp_path, profile_id, None)
    assert not (tmp_path / "model").exists()


def test_precision_hints_end_at_the_first_compute_reader(load_script, monkeypatch):
    quantize = load_script("quantize")
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Add", ["input", "input"], ["residual"], name="residual"),
                helper.make_node("Identity", ["residual"], ["layout"], name="layout"),
                helper.make_node("Relu", ["layout"], ["output"], name="head"),
            ],
            "boundary",
            [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 4])],
        )
    )
    original = [node.SerializeToString() for node in model.graph.node]
    monkeypatch.setattr(quantize, "regions", lambda _: {"normalization_residual": {"residual"}})

    quantize.annotate_precisions(model, quantize.precision_marks(model, ["normalization_residual"]))

    onnx.checker.check_model(model)
    hints = {node.output[0]: node for node in model.graph.node if node.domain == "ai.sima"}
    assert {name: helper.get_attribute_value(node.attribute[0]) for name, node in hints.items()} == {
        "residual": b"bfloat16",
        "output": b"int8",
    }
    restored = []
    for node in model.graph.node:
        if node.domain != "ai.sima":
            node.output[:] = [value.removesuffix("/unannotated") for value in node.output]
            restored.append(node.SerializeToString())
    assert restored == original


@pytest.mark.parametrize("form", ["gemm", "matmul_bias_first", "matmul_bias_last"])
def test_batched_attention_projections_preserve_outputs(load_script, form):
    import onnxruntime as ort

    surgery = load_script("surgery")
    tokens = surgery.TOKENS
    nodes, initializers, outputs = [], [], []
    rng = np.random.default_rng(42)
    initializers.append(numpy_helper.from_array(rng.normal(0, 0.02, (384, 384)).astype(np.float32), "weight"))
    initializers.extend(
        [
            numpy_helper.from_array(np.array([tokens, 384], np.int64), "flat_shape"),
            numpy_helper.from_array(np.array([1, tokens, 384], np.int64), "shape"),
        ]
    )
    for index in range(12):
        name = f"block{index}"
        bias = name + ".attn.proj.bias"
        initializers.append(numpy_helper.from_array(rng.normal(0, 0.02, 384).astype(np.float32), bias))
        if form == "gemm":
            nodes.extend(
                [
                    helper.make_node("Reshape", ["input", "flat_shape"], [name + "/flat"], name=name + "/flatten"),
                    helper.make_node(
                        "Gemm",
                        [name + "/flat", "weight", bias],
                        [name + "/projected"],
                        name=name + "/Gemm",
                        alpha=1.0,
                        beta=1.0,
                        transA=0,
                        transB=0,
                    ),
                    helper.make_node("Reshape", [name + "/projected", "shape"], [name], name=name + "/restore"),
                ]
            )
        else:
            inputs = [bias, name + "/projected"] if form == "matmul_bias_first" else [name + "/projected", bias]
            nodes.extend(
                [
                    helper.make_node("MatMul", ["input", "weight"], [name + "/projected"], name=name + "/MatMul"),
                    helper.make_node("Add", inputs, [name], name=name + "/Add"),
                ]
            )
        outputs.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, tokens, 384]))
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "attention",
            [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, tokens, 384])],
            outputs,
            initializers,
        ),
        opset_imports=[helper.make_opsetid("", 14)],
        ir_version=8,
    )
    model = onnx.shape_inference.infer_shapes(model)
    original = model.SerializeToString()
    rewritten = surgery.batched_attention_projections(model)
    onnx.checker.check_model(rewritten)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    image = rng.normal(size=(1, tokens, 384)).astype(np.float32)
    expected = ort.InferenceSession(original, options).run(None, {"input": image})
    actual = ort.InferenceSession(rewritten.SerializeToString(), options).run(None, {"input": image})
    for before, after in zip(expected, actual, strict=True):
        np.testing.assert_allclose(after, before, rtol=1e-5, atol=1e-6)


def test_unfused_learned_attention_projections_stay_int8(load_script):
    quantize = load_script("quantize")
    nodes = [
        helper.make_node("Div", ["input", "input"], [f"norm{index}"], name=f"/norm/Div{index}") for index in range(106)
    ]
    for index in range(12):
        prefix = f"/blocks.{index}/attn/"
        for name, operation, inputs in [
            ("Mul", "Mul", ["input", "scale"]),
            ("MatMul", "MatMul", ["q", "k"]),
            ("Softmax", "Softmax", ["scores"]),
            ("MatMul_1", "MatMul", ["probabilities", "v"]),
            ("qkv/MatMul", "MatMul", ["input", "weights"]),
            ("proj/MatMul", "MatMul", ["input", "weights"]),
        ]:
            nodes.append(helper.make_node(operation, inputs, [prefix + name], name=prefix + name))
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "regions",
            [],
            [],
            [
                numpy_helper.from_array(np.eye(384, dtype=np.float32), "weights"),
            ],
        )
    )

    selected = quantize.regions(model)["attention"]

    assert len(selected) == 48
    assert not any("/qkv/" in name or "/proj/" in name for name in selected)


def test_compiled_package_keeps_the_full_resolution_depth_map_and_its_declared_fidelity(
    compiled, model_dir, build_profile, load_script
):
    archive = compiled / "model" / f"{model_dir.name}_{build_profile}_mpk.tar.gz"
    declared = load_metadata(model_dir)["numerical_fidelity"]
    fidelity = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))

    surgery = load_script("surgery")
    audit_float32_single_mla_mpk(
        archive,
        {surgery.INPUT: surgery.INPUT_SHAPE},
        [surgery.OUTPUT_SHAPE],
        output_kernel=OUTPUT_KERNELS[build_profile],
    )
    assert (fidelity["model_id"], fidelity["build_profile_id"], fidelity["status"]) == (
        model_dir.name,
        build_profile,
        declared["status"],
    )
    assert fidelity["dataset"] == {key: declared["dataset"][key] for key in ("id", "variant", "sha256")}
    assert (fidelity["selection"], fidelity["samples"]) == (declared["selection"], declared["selection"]["samples"])
    assert [metric["name"] for metric in fidelity["metrics"]] == declared["outputs"]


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
    models = []
    for name in conversion_outputs(recipe.MODEL_DIR):
        (tmp_path / name).touch()
        models += ["--model", str(tmp_path / name)]
    monkeypatch.setattr(
        sys,
        "argv",
        ["compile.py", *models, "--output-dir", str(tmp_path / "out"), "--build-profile", "w16a16"] + arguments,
    )

    with pytest.raises(SystemExit) as stopped:
        recipe.main()

    assert stopped.value.code == 2
    assert message in capsys.readouterr().err
