"""Checks of EdgeTAM's compile recipe, its calibration tracker, and the MPKs a build publishes."""

from __future__ import annotations

import gc
import hashlib
import io
import json
import re
import shutil
import sys
import tarfile
import weakref
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model as load_metadata

OPSET = onnx_opset_version()
ROOT = Path(__file__).resolve().parents[4]
MODEL_DIR = ROOT / "models" / "edgetam"


@pytest.fixture
def compiler(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("compile")


@pytest.fixture
def helpers(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("utils.compile_helpers")


@pytest.fixture
def calibration(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("calibration")


@pytest.fixture
def quantize(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("quantize")


def test_every_build_profile_is_named_after_its_component_precisions(helpers: ModuleType) -> None:
    for profile in load_metadata(MODEL_DIR)["build_profiles"]:
        helpers.check_profile_id(profile["id"], helpers.profile_parameters(MODEL_DIR, profile["id"]))


def test_profile_id_writes_a_repeated_precision_once(compiler: ModuleType, helpers: ModuleType) -> None:
    parameters = {component: {"precision": "w8a8"} for component in compiler.COMPONENTS}
    helpers.check_profile_id("w8a8", parameters)
    parameters["mask_decoder"]["precision"] = "w16a16"
    with pytest.raises(ValueError, match="w8a8_w16a16_w8a8"):
        helpers.check_profile_id("w8a8", parameters)
    helpers.check_profile_id("w8a8_w16a16_w8a8", parameters)


def test_only_a_w16a16_image_encoder_runs_its_gelus_in_int8(quantize: ModuleType) -> None:
    assert quantize.int8_gelus("image_encoder", {"precision": "w16a16"})
    assert not quantize.int8_gelus("image_encoder", {"precision": "w8a16"})
    assert not quantize.int8_gelus("image_encoder", {"precision": "w8a8"})
    assert not quantize.int8_gelus("mask_decoder", {"precision": "w16a16"})


def _gelu_graph(onnx: ModuleType) -> Any:
    """One exported GELU, as five operations, between two convolutions of the image encoder."""
    helper, scope = onnx.helper, "/vision/stem/act1"
    value = helper.make_tensor_value_info
    weight = onnx.numpy_helper.from_array(np.ones((2, 2, 1, 1), np.float32), "weight")
    constants = [
        onnx.numpy_helper.from_array(np.float32(number), name)
        for name, number in (("root", 1.41), ("one", 1), ("half", 0.5))
    ]
    nodes = [
        helper.make_node("Conv", ["image", "weight"], ["features"], name="/vision/stem/conv1/Conv"),
        helper.make_node("Div", ["features", "root"], ["scaled"], name=f"{scope}/Div"),
        helper.make_node("Erf", ["scaled"], ["erf"], name=f"{scope}/Erf"),
        helper.make_node("Add", ["erf", "one"], ["shifted"], name=f"{scope}/Add"),
        helper.make_node("Mul", ["features", "shifted"], ["product"], name=f"{scope}/Mul"),
        helper.make_node("Mul", ["product", "half"], ["activated"], name=f"{scope}/Mul_1"),
        helper.make_node("Conv", ["activated", "weight"], ["image_embeddings"], name="/vision/stem/conv2/Conv"),
    ]
    graph = helper.make_graph(
        nodes,
        "gelu",
        [value("image", onnx.TensorProto.FLOAT, [1, 2, 4, 4])],
        [value("image_embeddings", onnx.TensorProto.FLOAT, [1, 2, 4, 4])],
        [weight, *constants],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])


@pytest.fixture
def one_gelu_quantize(quantize: ModuleType, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """quantize.py expecting the one GELU of _gelu_graph in the image encoder."""
    monkeypatch.setitem(quantize.INT8_GELUS, "image_encoder", (quantize.INT8_GELUS["image_encoder"][0], 1))
    return quantize


def test_gelu_marks_are_int8_on_each_gelu_and_bf16_on_the_operation_after_it(
    one_gelu_quantize: ModuleType, compiler: ModuleType
) -> None:
    onnx = pytest.importorskip("onnx")
    scope = "/vision/stem/act1"
    model = _gelu_graph(onnx)
    source = model.SerializeToString()

    assert one_gelu_quantize.gelu_marks(model, "image_encoder") == {
        f"{scope}/Mul_1": "int8",
        "/vision/stem/conv2/Conv": "bfloat16",
    }
    marked = one_gelu_quantize.apply_mixed_precision(model, "w16a16_w8a16_w16a16_w8a8")

    assert model.SerializeToString() == source
    assert compiler.annotated_precisions(marked) == {"bfloat16": 1, "int8": 1}
    annotations = {
        node.input[0]: onnx.helper.get_attribute_value(node.attribute[0]).decode()
        for node in marked.graph.node
        if node.op_type == "AnnotatePrecision"
    }
    assert annotations == {"activated/unannotated": "int8", "image_embeddings/unannotated": "bfloat16"}
    assert [value.name for value in marked.graph.input] == ["image"]
    assert [value.name for value in marked.graph.output] == ["image_embeddings"]


def test_gelu_marks_reject_another_gelu_count(quantize: ModuleType) -> None:
    onnx = pytest.importorskip("onnx")

    with pytest.raises(ValueError, match="expected 27 image_encoder GELUs, found 1"):
        quantize.apply_mixed_precision(_gelu_graph(onnx), "w16a16_w8a16_w16a16_w8a8")


def test_an_int8_image_encoder_compiles_its_graph_unmarked(
    one_gelu_quantize: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    onnx = pytest.importorskip("onnx")
    model = _gelu_graph(onnx)
    monkeypatch.setattr(
        one_gelu_quantize, "component_parameters", lambda model_dir, profile_id, component_id: {"precision": "w8a8"}
    )

    assert one_gelu_quantize.apply_mixed_precision(model, "w8a8_w8a16_w16a16_w8a8") is model


@pytest.mark.parametrize("component", ["image_encoder", "memory_attention", "mask_decoder", "memory_encoder"])
def test_each_component_quantizes_is_checked_compiles_and_is_audited(
    one_gelu_quantize: ModuleType,
    compiler: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    component: str,
) -> None:
    onnx = pytest.importorskip("onnx")
    profile_id = "w16a16_w8a16_w16a16_w8a8"
    model_name = f"edgetam_{profile_id}_{component}"
    graph, marked_graph = tmp_path / f"{component}.onnx", tmp_path / f"{component}-annotated.onnx"
    onnx.save(_gelu_graph(onnx), graph)
    published = graph.read_bytes()
    parameters = compiler.profile_parameters(MODEL_DIR, profile_id)[component]
    compiler.CalibrationSet(samples=["sample"], checks=["check"]).save(tmp_path / "calibration.pkl")
    seen, steps = {}, []

    class Quantized:
        def compile(self, *, output_path: str, **options: Any) -> None:
            steps.append("compile")
            seen["compile"] = options
            (Path(output_path) / f"{model_name}_mpk.tar.gz").write_bytes(b"mpk")

    class Loaded:
        def quantize(self, **options: Any) -> Quantized:
            steps.append("quantize")
            seen["quantize"] = options
            return Quantized()

    def importer(path: str, **options: Any) -> str:
        seen["graph"], seen["importer"] = Path(path), options
        seen["marks"] = compiler.annotated_precisions(onnx.load(path))
        return "importer"

    def compare(quantized: Any, name: str, reference: Path, checks: list) -> None:
        steps.append("compare")
        seen["compare"] = (name, reference, checks)

    monkeypatch.setattr(compiler, "onnx_source", importer)
    monkeypatch.setattr(compiler, "load_model", lambda imported, target: Loaded())
    monkeypatch.setattr(compiler, "prepare_calibration_data", lambda name, samples: {name: samples})
    monkeypatch.setattr(compiler, "InputName", lambda name: ("input", name))
    monkeypatch.setattr(compiler, "DataGenerator", lambda data: [data])
    monkeypatch.setattr(compiler, "convert_data_generator_to_iterable", tuple)
    monkeypatch.setattr(compiler, "quantization_config", lambda values: ("config", values["precision"]))
    monkeypatch.setattr(compiler, "require_int8_gelus", lambda quantized, name: steps.append(f"INT8 GELUs of {name}"))
    monkeypatch.setattr(compiler, "compare_with_fp32", compare)
    monkeypatch.setattr(compiler, "audit_mpk", lambda archive, name: seen.update(audit=(archive, name)))

    marked = component == "image_encoder"
    compiler.compile_component(
        component,
        graph=graph,
        compiled_graph=marked_graph if marked else graph,
        profile_id=profile_id,
        parameters=parameters,
        calibration_path=tmp_path / "calibration.pkl",
        build_dir=tmp_path,
    )

    shapes = {name: tuple(shape) for name, shape in compiler.INTERFACES[component]["inputs"].items()}
    assert seen["importer"] == {"shape_dict": shapes, "layout": "NCHW", "flexible_batch_size": False}
    assert seen["quantize"]["calibration_data"] == ({("input", component): ["sample"]},)
    assert seen["quantize"]["quantization_config"] == ("config", parameters["precision"])
    assert seen["quantize"]["model_name"] == model_name
    assert set(seen["compile"]) == {"log_level"}
    assert seen["audit"] == (tmp_path / component / f"{model_name}_mpk.tar.gz", component)
    # The converted graph stays unmarked for the check against FP32.
    assert graph.read_bytes() == published
    assert seen["compare"] == (component, graph, ["check"])
    # Only the W16A16 image encoder compiles a marked copy and checks its GELUs.
    if marked:
        assert (seen["graph"], seen["marks"]) == (marked_graph, {"bfloat16": 1, "int8": 1})
        assert steps == ["quantize", "INT8 GELUs of image_encoder", "compare", "compile"]
    else:
        assert (seen["graph"], seen["marks"]) == (graph, {})
        assert steps == ["quantize", "compare", "compile"]


@pytest.mark.parametrize("finite", [True, False])
def test_quantized_outputs_are_compared_channels_first_and_must_be_finite(
    compiler: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, finite: bool
) -> None:
    rng = np.random.default_rng(0)
    interface = compiler.INTERFACES["mask_decoder"]
    feeds = {name: rng.normal(size=shape).astype(np.float32) for name, shape in interface["inputs"].items()}
    expected = {name: rng.normal(size=shape).astype(np.float32) for name, shape in interface["outputs"].items()}
    executed = []

    class Quantized:
        def execute(self, *, inputs: dict, use_jax: bool) -> list[np.ndarray]:
            executed.append((inputs, use_jax))
            values = [value.transpose(0, 2, 3, 1) if value.ndim == 4 else value for value in expected.values()]
            return values if finite else [values[0] * np.nan, *values[1:]]

    monkeypatch.setattr(compiler, "InputName", str)
    monkeypatch.setattr(
        compiler,
        "reference_outputs",
        lambda graph, names, checks: {name: np.stack([expected[name]] * len(checks)) for name in names},
    )

    if finite:
        compiler.compare_with_fp32(Quantized(), "mask_decoder", Path("graph.onnx"), [feeds, feeds])
        printed = capsys.readouterr().out
        assert printed.startswith("mask_decoder quantized/FP32 cosine on the check clip: ")
        cosines = [float(value) for value in re.findall(r": ([0-9.]+)[,}]", printed)]
        assert cosines == pytest.approx([1.0] * len(expected))
    else:
        with pytest.raises(RuntimeError, match="not finite"):
            compiler.compare_with_fp32(Quantized(), "mask_decoder", Path("graph.onnx"), [feeds, feeds])
    assert len(executed) == 2 and all(use_jax for _, use_jax in executed)
    np.testing.assert_array_equal(
        executed[0][0]["high_res_features_0"], feeds["high_res_features_0"].transpose(0, 2, 3, 1)
    )


def _stand_in_builds(compiler: ModuleType, monkeypatch: pytest.MonkeyPatch, write_marked: bool) -> list[str]:
    """Replace each component's process with one that writes its MPK, and record the order they run in."""
    built = []

    def build(target: Any, *, component: str, compiled_graph: Path, graph: Path, build_dir: Path, **_: Any) -> None:
        assert target is compiler.compile_component
        built.append(component)
        if write_marked and compiled_graph != graph:
            compiled_graph.write_bytes(b"marked")
        (build_dir / component).mkdir()
        (build_dir / component / f"edgetam_{component}_mpk.tar.gz").write_bytes(b"mpk")

    monkeypatch.setattr(
        compiler,
        "save_calibration_sets",
        lambda graphs, dataset, clips, counts, check_frames, build_dir: dict.fromkeys(graphs, build_dir),
    )
    monkeypatch.setattr(compiler, "run_in_subprocess", build)
    return built


def test_compile_outputs_record_the_graph_each_component_compiled(
    compiler: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    graphs = {}
    for component in compiler.COMPONENTS:
        graphs[component] = tmp_path / f"{component}.onnx"
        graphs[component].write_bytes(component.encode())
    # The image encoder runs its GELUs in INT8, so it compiles a marked copy.
    built = _stand_in_builds(compiler, monkeypatch, write_marked=True)

    archives = compiler.compile_model(graphs, tmp_path / "out", "w16a16_w8a16_w16a16_w8a8", tmp_path / "davis.tar")

    assert built == list(archives) == compiler.COMPONENTS
    manifest = json.loads((tmp_path / "out" / "compile-outputs.json").read_text(encoding="utf-8"))
    assert [tmp_path / "out" / output["mpk_path"] for output in manifest["outputs"]] == list(archives.values())
    assert all(output["mpk_sha256"] == hashlib.sha256(b"mpk").hexdigest() for output in manifest["outputs"])
    hashes = {graph["component_id"]: graph["sha256"] for graph in manifest["derived_graphs"]}
    expected = {component: hashlib.sha256(component.encode()).hexdigest() for component in compiler.COMPONENTS}
    expected["image_encoder"] = hashlib.sha256(b"marked").hexdigest()
    assert hashes == expected
    # The converted graph stays unmarked for the check against FP32.
    assert graphs["image_encoder"].read_bytes() == b"image_encoder"


def test_compile_fails_when_the_marked_graph_is_missing(
    compiler: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    graphs = {component: tmp_path / f"{component}.onnx" for component in compiler.COMPONENTS}
    for graph in graphs.values():
        graph.write_bytes(b"graph")
    _stand_in_builds(compiler, monkeypatch, write_marked=False)

    with pytest.raises(FileNotFoundError, match="image_encoder-annotated.onnx"):
        compiler.compile_model(graphs, tmp_path / "out", "w16a16_w8a16_w16a16_w8a8", tmp_path / "davis.tar")
    assert not (tmp_path / "out").exists()


def test_saving_calibration_sets_keeps_none_in_memory(
    compiler: ModuleType,
    helpers: ModuleType,
    calibration: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    alive = []

    def calibration_sets(*arguments: Any) -> dict:
        sets = {component: compiler.CalibrationSet(samples=[], checks=[]) for component in compiler.COMPONENTS}
        alive.extend(weakref.ref(calibration) for calibration in sets.values())
        return sets

    monkeypatch.setattr(calibration, "calibration_sets", calibration_sets)

    paths = helpers.save_calibration_sets({}, tmp_path / "davis.tar", 12, {}, 8, tmp_path)
    gc.collect()

    assert paths == {component: tmp_path / f"{component}-calibration.pkl" for component in compiler.COMPONENTS}
    assert all(path.exists() for path in paths.values())
    assert all(reference() is None for reference in alive)


def test_calibration_data_stacks_each_input_channels_last_in_sample_order(calibration: ModuleType) -> None:
    samples = [
        {
            name: np.full(shape, index, np.float32)
            for name, shape in calibration.INTERFACES["mask_decoder"]["inputs"].items()
        }
        for index in range(3)
    ]

    data = calibration.prepare_calibration_data("mask_decoder", samples)

    assert list(data) == list(calibration.INTERFACES["mask_decoder"]["inputs"])
    for name, shape in calibration.INTERFACES["mask_decoder"]["inputs"].items():
        expected = [3, *shape[2:], shape[1]] if len(shape) == 4 else [3 * shape[0], *shape[1:]]
        assert list(data[name].shape) == expected
        assert data[name][:, ..., 0].reshape(3, -1)[:, 0].tolist() == [0, 1, 2]


def test_a_build_fails_when_a_listed_gelu_does_not_run_in_int8(
    quantize: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        sys.modules, "afe.core.configs", SimpleNamespace(QuantizationPrecision=SimpleNamespace(INT_8="int8"))
    )
    gelu, count = type("GeluOp", (), {}), quantize.INT8_GELUS["image_encoder"][1]

    def quantized(int8: int) -> SimpleNamespace:
        precisions = ["int8"] * int8 + ["bfloat16"] * (count - int8)
        nodes = [
            SimpleNamespace(
                ir=SimpleNamespace(
                    operation=gelu(),
                    quant_config=SimpleNamespace(quantization_precision=SimpleNamespace(value=precision)),
                )
            )
            for precision in precisions
        ]
        return SimpleNamespace(_net=SimpleNamespace(iter_nodes_recursive=lambda: iter(nodes)))

    quantize.require_int8_gelus(quantized(count), "image_encoder")
    with pytest.raises(RuntimeError, match=f"{count - 1} of {count} image_encoder GELUs"):
        quantize.require_int8_gelus(quantized(count - 1), "image_encoder")


def _mpk_manifest(compiler: ModuleType, component: str) -> dict:
    interface = compiler.INTERFACES[component]
    return {
        "input_nodes": [{"name": name, "size": int(np.prod(shape)) * 4} for name, shape in interface["inputs"].items()],
        "plugins": [
            {"sequence": 0, "processor": "EV74", "config_params": {"kernel": "quantize"}},
            {"sequence": 1, "processor": "MLA", "config_params": {}},
            {
                "sequence": 2,
                "processor": "EV74",
                "config_params": {"kernel": "dequantization_transform"},
                "output_nodes": [{"size": int(np.prod(shape)) * 4} for shape in interface["outputs"].values()],
            },
        ],
    }


def _write_mpk(path: Path, manifest: dict, extra: tuple[str, ...] = ()) -> None:
    files = [("model.elf", b"elf"), ("model_mpk.json", json.dumps(manifest).encode())]
    files += [(name, b"code") for name in extra]
    with tarfile.open(path, "w:gz") as stream:
        for name, content in files:
            info = tarfile.TarInfo(name)
            info.size = len(content)
            stream.addfile(info, io.BytesIO(content))


def _drop_an_input(manifest: dict) -> None:
    manifest["input_nodes"].pop()


def _shrink_an_output(manifest: dict) -> None:
    manifest["plugins"][-1]["output_nodes"][0]["size"] = 4


def _add_an_mla_segment(manifest: dict) -> None:
    manifest["plugins"].insert(2, {"sequence": 1, "processor": "MLA", "config_params": {}})


def _add_host_code(manifest: dict) -> None:
    manifest["plugins"].insert(2, {"sequence": 1, "processor": "A65", "config_params": {}})


def _add_unnamed_processor(manifest: dict) -> None:
    manifest["plugins"].insert(2, {"sequence": 1, "config_params": {}})


@pytest.mark.parametrize("component", ["image_encoder", "memory_attention", "mask_decoder", "memory_encoder"])
def test_mpk_audit_accepts_one_mla_segment_with_the_declared_interface(
    tmp_path: Path, compiler: ModuleType, component: str
) -> None:
    archive = tmp_path / "model_mpk.tar.gz"
    _write_mpk(archive, _mpk_manifest(compiler, component))
    compiler.audit_mpk(archive, component)


@pytest.mark.parametrize(
    ("component", "break_manifest"),
    [
        *(
            (component, break_manifest)
            for component in ("image_encoder", "memory_attention", "mask_decoder", "memory_encoder")
            for break_manifest in (_drop_an_input, _shrink_an_output)
        ),
        # Placement does not depend on the component's interface.
        ("memory_encoder", _add_an_mla_segment),
        ("memory_encoder", _add_host_code),
        ("memory_encoder", _add_unnamed_processor),
    ],
)
def test_mpk_audit_rejects_another_interface_or_placement(
    tmp_path: Path, compiler: ModuleType, component: str, break_manifest: Callable[[dict], None]
) -> None:
    manifest = _mpk_manifest(compiler, component)
    break_manifest(manifest)
    archive = tmp_path / "model_mpk.tar.gz"
    _write_mpk(archive, manifest)
    with pytest.raises(RuntimeError):
        compiler.audit_mpk(archive, component)


@pytest.mark.parametrize("shared_object", ["lib/libpost.so", "lib/libpost.so.1"])
def test_mpk_audit_rejects_a_shared_object(tmp_path: Path, compiler: ModuleType, shared_object: str) -> None:
    archive = tmp_path / "model_mpk.tar.gz"
    _write_mpk(archive, _mpk_manifest(compiler, "image_encoder"), (shared_object,))
    with pytest.raises(RuntimeError, match="shared objects"):
        compiler.audit_mpk(archive, "image_encoder")


@pytest.mark.parametrize("precision", ["w8a8", "w8a16", "w16a16"])
def test_every_precision_calibrates_with_histogram_mse(quantize: ModuleType, precision: str) -> None:
    defines = sys.modules["afe.apis.defines"]
    quantize.quantization_config({"precision": precision, "calibration_bins": 2048})
    arguments = defines.QuantizationParams.call_args.kwargs
    defines.HistogramMSEMethod.assert_called_with(2048)
    assert arguments["calibration_method"] is defines.HistogramMSEMethod.return_value
    # A16 activations are BF16 and W16 weights too; A8 activations are asymmetric INT8 and W8 weights per-channel
    # INT8. Only W8A16 scales each token's activations on their own.
    if precision.endswith("a16"):
        assert arguments["activation_quantization_scheme"] is defines.bfloat16_scheme.return_value
    else:
        defines.quantization_scheme.assert_any_call(asymmetric=True, per_channel=False, bits=8)
    if precision.startswith("w8"):
        defines.quantization_scheme.assert_any_call(asymmetric=False, per_channel=True, bits=8)
    assert arguments.get("per_token_quant", False) == (precision == "w8a16")


@pytest.mark.parametrize("precision", ["w4a8", "w4a16"])
def test_an_unsupported_precision_fails_before_reading_calibration_bins(
    precision: str, monkeypatch: pytest.MonkeyPatch, quantize: ModuleType
) -> None:
    # A precision this recipe does not configure must name itself, not fail on calibration_bins it never declares.
    defines = MagicMock()
    monkeypatch.setitem(sys.modules, "afe.apis.defines", defines)

    with pytest.raises(ValueError, match=f"unsupported precision: {precision}"):
        quantize.quantization_config({"precision": precision})
    defines.HistogramMSEMethod.assert_not_called()
    defines.QuantizationParams.assert_not_called()


def test_calibration_sets_spread_samples_over_earlier_clips_and_check_on_the_last(
    calibration: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    clips = [
        {component: [{"clip": clip, "frame": frame} for frame in range(8)] for component in calibration.COMPONENTS}
        for clip in range(3)
    ]
    monkeypatch.setattr(calibration, "tracked_clips", lambda graphs, dataset, count, kept_frames: clips)
    counts = dict.fromkeys(calibration.COMPONENTS, 4)
    sets = calibration.calibration_sets({}, Path("unused"), 3, counts, 4)
    chosen = [(sample["clip"], sample["frame"]) for sample in sets["memory_encoder"].samples]
    assert chosen == [(0, 0), (0, 5), (1, 2), (1, 7)]
    checks = [(check["clip"], check["frame"]) for check in sets["memory_encoder"].checks]
    assert checks == [(2, 0), (2, 2), (2, 5), (2, 7)]
    with pytest.raises(ValueError, match="needs 17"):
        calibration.calibration_sets({}, Path("unused"), 3, dict.fromkeys(calibration.COMPONENTS, 17), 4)


def _write_cal(root: Path) -> np.ndarray:
    """A one-sequence cal split under root/davis; return its first frame's object IDs."""
    from PIL import Image

    object_ids = np.zeros((48, 64), np.uint8)
    object_ids[4:8, 4:8] = 1
    object_ids[20:40, 10:50] = 2
    for frame in ("00000", "00001"):
        for folder in ("cal", "annotations"):
            (root / "davis" / folder / "bear").mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((48, 64, 3), 90, np.uint8)).save(root / "davis" / "cal" / "bear" / f"{frame}.jpg")
        annotation = Image.fromarray(object_ids, mode="P")
        annotation.putpalette([0, 0, 0, 128, 0, 0, 0, 128, 0])
        annotation.save(root / "davis" / "annotations" / "bear" / f"{frame}.png")
    (root / "davis" / "cal.txt").write_text("bear\n", encoding="utf-8")
    return object_ids


def test_cal_sequences_read_alike_from_the_archive_and_its_extracted_directory(
    calibration: ModuleType, tmp_path: Path
) -> None:
    pytest.importorskip("PIL")
    object_ids = _write_cal(tmp_path)
    archive = tmp_path / "datasets__davis_2017_cal.tgz"
    with tarfile.open(archive, "w:gz") as stream:
        stream.add(tmp_path / "davis", arcname="davis")

    renamed = tmp_path / "davis-2017-cal"
    shutil.copytree(tmp_path / "davis", renamed)
    for dataset in (archive, tmp_path, tmp_path / "davis", renamed):
        with calibration.DavisCal(dataset) as cal:
            assert cal.sequences() == ["bear"] and cal.frames("bear") == ["00000", "00001"]
            assert cal.image("bear", "00000").size == (64, 48)
            np.testing.assert_array_equal(cal.object_ids("bear", "00001"), object_ids)


def test_the_first_frame_is_prompted_on_its_largest_object(calibration: ModuleType, tmp_path: Path) -> None:
    import random

    pytest.importorskip("PIL")
    mask = calibration.largest_object(_write_cal(tmp_path))
    assert mask.sum() == 20 * 40 and mask[20, 10]
    with pytest.raises(ValueError, match="no annotated object"):
        calibration.largest_object(np.zeros((48, 64), np.uint8))

    # Points are scaled from the 64x48 frame to the 1024x1024 model input: 16 times across, 1024 / 48 times down.
    box = calibration.first_frame_prompt(mask, "box", random.Random(0))
    assert box.types == ("box_top_left", "box_bottom_right")
    np.testing.assert_allclose(box.points, [(160, 20 * 1024 / 48), (800, 40 * 1024 / 48)])
    click = calibration.first_frame_prompt(mask, "click_and_background", random.Random(0))
    (inside_x, inside_y), (outside_x, outside_y) = click.points
    assert click.types == ("foreground", "background")
    assert mask[int(inside_y * 48 / 1024), int(inside_x / 16)]
    assert not mask[int(outside_y * 48 / 1024), int(outside_x / 16)]


def test_prompt_inputs_normalize_points_and_pad_the_other_slots(calibration: ModuleType) -> None:
    inputs = calibration.Prompt(((511.5, 0.0),), ("foreground",)).inputs()
    assert inputs["point_coords"].shape == (1, 2, 1, 3)
    assert inputs["point_types"].shape == (1, 5, 1, 3)
    np.testing.assert_allclose(inputs["point_coords"][0, :, 0, 0], [0.0, 1 / 1024 - 1])
    assert inputs["point_types"][0, :, 0].argmax(0).tolist() == [2, 0, 0]
    assert calibration.NO_PROMPT.inputs()["point_types"][0, 0, 0].tolist() == [1, 1, 1]
    with pytest.raises(ValueError, match="up to 2 points"):
        calibration.Prompt(((0, 0),) * 3, ("foreground",) * 3)


def test_memory_bank_holds_the_prompted_frame_first_then_the_latest_frames(calibration: ModuleType) -> None:
    tracker = calibration.Tracker(sessions={})
    for frame in range(9):
        tracker.memories.append(np.full((1, 512, 64), frame, np.float32))
        tracker.pointers.append(np.full(256, frame, np.float32))
    bank = tracker.bank()
    slots = bank["memories"][0, ::512, 0]
    assert slots.tolist() == [0, 8, 7, 6, 5, 4, 3]
    assert bank["memory_mask"].tolist() == [[1] * 7]
    assert bank["object_pointers"][0, :9, 0].tolist() == [0, 8, 7, 6, 5, 4, 3, 2, 1]
    assert bank["object_pointer_mask"][0].tolist() == [1] * 9 + [0] * 7


def _decoded(masks: np.ndarray, scores: list[float], object_score: float) -> dict[str, np.ndarray]:
    return {
        "mask_logits": masks[None],
        "iou_scores": np.array([scores], np.float32),
        "object_score_logits": np.array([[object_score]], np.float32),
        "object_pointers": np.arange(4, dtype=np.float32).reshape(1, 4, 1).repeat(256, axis=2),
    }


def test_mask_choice_follows_transformers_multimask_rules(calibration: ModuleType) -> None:
    masks = np.stack([np.full((256, 256), value, np.float32) for value in (1.0, 2.0, 3.0, 4.0)])
    # With one or no point: the best of masks 1-3 and its pointer.
    mask, pointer = calibration.select_mask(_decoded(masks, [0.9, 0.1, 0.8, 0.2], 1.0), multimask=True)
    assert mask[0, 0] == 3.0 and pointer[0] == 2
    # With more points: mask 0 while it is stable, and always pointer 0.
    mask, pointer = calibration.select_mask(_decoded(masks, [0.1, 0.1, 0.8, 0.2], 1.0), multimask=False)
    assert mask[0, 0] == 1.0 and pointer[0] == 0
    unstable = masks.copy()
    unstable[0, :128] = 0.0
    mask, pointer = calibration.select_mask(_decoded(unstable, [0.1, 0.1, 0.8, 0.2], 1.0), multimask=False)
    assert mask[0, 0] == 3.0 and pointer[0] == 0
    # A mask 0 that is empty at both stability thresholds is stable, so it stays.
    empty = masks.copy()
    empty[0] = -1.0
    mask, pointer = calibration.select_mask(_decoded(empty, [0.1, 0.1, 0.8, 0.2], 1.0), multimask=False)
    assert mask[0, 0] == -1.0 and pointer[0] == 0
    # An absent object's mask is all background.
    mask, _ = calibration.select_mask(_decoded(masks, [0.9, 0.1, 0.8, 0.2], -1.0), multimask=True)
    assert (mask == calibration.NO_OBJECT_LOGIT).all()


def test_compiled_build_holds_one_audited_mpk_per_component_in_run_order(compiled: Path, compiler: ModuleType) -> None:
    manifest = json.loads((compiled / "compile-outputs.json").read_text(encoding="utf-8"))
    assert [output["component_id"] for output in manifest["outputs"]] == compiler.COMPONENTS
    assert [graph["component_id"] for graph in manifest["derived_graphs"]] == compiler.COMPONENTS
    for output in manifest["outputs"]:
        compiler.audit_mpk(compiled / output["mpk_path"], output["component_id"])


def test_a_killed_build_process_fails_the_build(compiler: ModuleType) -> None:
    with pytest.raises(RuntimeError, match="exit code 1"):
        compiler.run_in_subprocess(sys.exit)


@pytest.mark.parametrize("code", [None, 0, 1])
def test_a_compiler_exit_fails_the_component_that_raised_it(code: int | None) -> None:
    from model_utils.compile import _run_subprocess_worker

    def compile_component(component: str) -> None:
        raise SystemExit(code)

    with pytest.raises(RuntimeError, match="compile_component failed"):
        _run_subprocess_worker(compile_component, {"component": "mask_decoder"})


def test_object_gate_is_a_step_except_just_above_zero(load_script: Callable[[str], ModuleType]) -> None:
    gate = load_script("surgery").object_gate(np.array([-1.0, 0.0, 5e-5, 1e-4, 3.0]))
    # transformers' score > 0 is already 1 at 5e-5, where this gate is half open.
    assert gate.tolist() == pytest.approx([0.0, 0.0, 0.5, 1.0, 1.0])
