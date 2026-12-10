from __future__ import annotations

import io
import json
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.errors import ValidationError
from model_registry.model import load_model as load_metadata
from model_registry.model_tests import load_model_tests

OPSET = onnx_opset_version()
ROOT = Path(__file__).resolve().parents[4]
MODEL_DIR = ROOT / "models" / "yolov8m_seg"


def test_letterbox_geometry_matches_ultralytics_rounding(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")

    # 500x375 scales up by 1.28 to 640x480 and pads 80 rows above and below.
    assert calibration.letterbox_geometry(500, 375) == (1.28, (640, 480), (0, 80, 0, 80))
    # An odd padding puts the extra row at the bottom.
    assert calibration.letterbox_geometry(640, 427) == (1.0, (640, 427), (0, 106, 0, 107))
    assert calibration.letterbox_geometry(1280, 960) == (0.5, (640, 480), (0, 80, 0, 80))


def test_letterbox_centres_the_image_on_114_padding(load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("cv2")
    calibration = load_script("calibration")

    result = calibration.letterbox(np.full((427, 640, 3), 200, np.uint8))

    assert result.shape == (640, 640, 3)
    assert (result[:106] == 114).all() and (result[106:533] == 200).all() and (result[533:] == 114).all()


def test_preprocessing_returns_rgb_hwc_in_unit_range(load_script: Callable[[str], ModuleType]) -> None:
    cv2 = pytest.importorskip("cv2")
    calibration = load_script("calibration")
    blue = np.zeros((320, 320, 3), np.uint8)
    blue[..., 0] = 255
    _, content = cv2.imencode(".png", blue)

    result = calibration.preprocess_image(content.tobytes())

    assert result.shape == (640, 640, 3)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result[320, 320], [0, 0, 1])


def test_calibration_draws_a_seeded_sample_from_cal2017_only(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
) -> None:
    calibration = load_script("calibration")
    archive = tmp_path / "coco.tgz"
    with tarfile.open(archive, "w:gz") as stream:
        for split in ("cal2017", "val2017"):
            for index in range(6):
                info = tarfile.TarInfo(f"mini/{split}/{index:012d}.webp")
                info.size = 1
                stream.addfile(info, io.BytesIO(b"x"))

    names = calibration.calibration_names(archive, 4)

    assert names == calibration.calibration_names(archive, 4)
    assert len(set(names)) == 4
    assert all(Path(name).parent.name == "cal2017" for name in names)
    with pytest.raises(ValueError, match="cannot select 7"):
        calibration.calibration_names(archive, 7)


def _source_graph(
    load_script: Callable[[str], ModuleType],
    constant_weight: bool = False,
    proto_op: str = "Mul",
) -> onnx.ModelProto:
    """Nine strided Convs at the Ultralytics head names and a SiLU-closed prototype output1, plus an unrelated
    output0 the cut drops."""
    anchors = sum((640 // stride) ** 2 for stride in (8, 16, 32))
    surgery = load_script("surgery")
    helper = onnx.helper
    nodes, initializers = [], []
    for (name, head), shape in zip(surgery.HEADS.items(), surgery.OUTPUT_SHAPES.values()):
        stride = 640 // shape[2]
        weight = np.full((shape[1], 3, stride, stride), 1 / (stride + 1), np.float32)
        if constant_weight and name == "bbox_0":
            nodes.append(helper.make_node("Constant", [], [f"{name}_w"], value=onnx.numpy_helper.from_array(weight)))
        else:
            initializers.append(onnx.numpy_helper.from_array(weight, f"{name}_w"))
        nodes.append(helper.make_node("Conv", ["images", f"{name}_w"], [head], strides=[stride, stride]))
    initializers.append(onnx.numpy_helper.from_array(np.full((32, 3, 4, 4), 0.01, np.float32), "proto_w"))
    nodes.append(helper.make_node("Conv", ["images", "proto_w"], ["proto_conv"], strides=[4, 4]))
    if proto_op == "Mul":
        nodes.append(helper.make_node("Sigmoid", ["proto_conv"], ["proto_gate"]))
        nodes.append(helper.make_node("Mul", ["proto_conv", "proto_gate"], ["output1"]))
    else:
        nodes.append(helper.make_node(proto_op, ["proto_conv"], ["output1"]))
    nodes.append(
        helper.make_node(
            "Constant", [], ["output0"], value=onnx.numpy_helper.from_array(np.zeros((1, 116, anchors), np.float32))
        )
    )
    graph = helper.make_graph(
        nodes,
        "fixture",
        [helper.make_tensor_value_info("images", onnx.TensorProto.FLOAT, [1, 3, 640, 640])],
        [
            helper.make_tensor_value_info("output0", onnx.TensorProto.FLOAT, [1, 116, anchors]),
            helper.make_tensor_value_info("output1", onnx.TensorProto.FLOAT, [1, 32, 160, 160]),
        ],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=10)


def test_surgery_cuts_at_the_nine_raw_heads_and_the_prototypes_in_order(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
) -> None:
    surgery = load_script("surgery")
    source = tmp_path / "source.onnx"
    onnx.save(_source_graph(load_script), source)

    cut = onnx.load(surgery.prepare_model(source, tmp_path / "out"))

    outputs = {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in cut.graph.output}
    heads = [f"{name}_{level}" for name in ("bbox", "class_logit", "mask_coeff") for level in range(3)]
    assert list(outputs) == surgery.OUTPUTS == [*heads, "mask_proto"]
    assert outputs == surgery.OUTPUT_SHAPES
    assert outputs["bbox_0"] == [1, 64, 80, 80] and outputs["class_logit_2"] == [1, 80, 20, 20]
    assert outputs["mask_coeff_2"] == [1, 32, 20, 20] and outputs["mask_proto"] == [1, 32, 160, 160]
    assert [node.op_type for node in cut.graph.node] == ["Conv"] * 10 + ["Sigmoid", "Mul"]


def test_surgery_folds_static_computation_and_preserves_head_values(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    import onnxruntime as ort

    surgery = load_script("surgery")
    model = _source_graph(load_script, constant_weight=True)
    # Different nonzero weights make this a numerical test of the cut and constant folding.
    for index, initializer in enumerate(model.graph.initializer):
        array = onnx.numpy_helper.to_array(initializer)
        initializer.CopyFrom(onnx.numpy_helper.from_array(np.full_like(array, (index + 1) / 100), initializer.name))
    source = tmp_path / "source.onnx"
    onnx.save(model, source)
    expected = onnx.ModelProto()
    expected.CopyFrom(model)
    del expected.graph.output[:]
    expected.graph.output.extend(
        onnx.helper.make_tensor_value_info(head, onnx.TensorProto.FLOAT, shape)
        for head, shape in zip([*surgery.HEADS.values(), "output1"], surgery.OUTPUT_SHAPES.values())
    )
    cut_path = surgery.prepare_model(source, tmp_path / "out")
    cut = onnx.load(cut_path)
    assert not {node.op_type for node in cut.graph.node} & {"Constant", "Shape"}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    providers = ["CPUExecutionProvider"]
    before = ort.InferenceSession(expected.SerializeToString(), sess_options=options, providers=providers)
    after = ort.InferenceSession(str(cut_path), sess_options=options, providers=providers)
    sample = np.random.default_rng(352).uniform(0, 1, surgery.INPUT_SHAPE).astype(np.float32)
    for original, rewritten in zip(before.run(None, {"images": sample}), after.run(None, {"images": sample})):
        np.testing.assert_allclose(rewritten, original, rtol=1e-6, atol=1e-6)


def test_surgery_requires_the_prototype_silu(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")
    source = tmp_path / "source.onnx"
    onnx.save(_source_graph(load_script, proto_op="Relu"), source)

    with pytest.raises(ValueError, match="no SiLU Mul produces output1"):
        surgery.prepare_model(source, tmp_path / "out")


def _mpk_manifest(compile_module: ModuleType) -> dict:
    sizes = compile_module.OUTPUT_BYTES
    return {
        "input_nodes": [{"name": "images", "size": 1 * 3 * 640 * 640 * 4}],
        "plugins": [
            {"sequence": 0, "processor": "EV74", "config_params": {"kernel": "quantize"}},
            {"sequence": 1, "processor": "MLA", "config_params": {}},
            {
                "sequence": 2,
                "processor": "EV74",
                "config_params": {"kernel": "pass_through"},
                "output_nodes": [{"size": size} for size in sizes],
            },
        ],
    }


def _write_mpk(path: Path, manifest: dict) -> None:
    with tarfile.open(path, "w:gz") as stream:
        for name, content in (("model.elf", b"elf"), ("model_mpk.json", json.dumps(manifest).encode())):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            stream.addfile(info, io.BytesIO(content))


@pytest.mark.parametrize("case", ["valid", "reordered", "two_mla", "host"])
def test_mpk_audit_requires_one_mla_segment_and_the_declared_interface(
    tmp_path: Path,
    case: str,
    load_script: Callable[[str], ModuleType],
) -> None:
    compile_module = load_script("compile")
    manifest = _mpk_manifest(compile_module)
    plugins = manifest["plugins"]
    if case == "reordered":
        outputs = plugins[-1]["output_nodes"]
        outputs[0], outputs[3] = outputs[3], outputs[0]
    elif case == "two_mla":
        plugins.insert(2, {"sequence": 1, "processor": "MLA", "config_params": {}})
    elif case == "host":
        plugins.insert(2, {"sequence": 1, "processor": "A65", "config_params": {}})
    archive = tmp_path / "model_mpk.tar.gz"
    _write_mpk(archive, manifest)

    if case == "valid":
        compile_module.audit_mpk(archive)
    else:
        with pytest.raises(RuntimeError):
            compile_module.audit_mpk(archive)


@pytest.mark.parametrize("profile_id", ["w16a16", "w8a8", "w8a16"])
def test_compile_reads_the_declared_build_parameters(load_script: Callable[[str], ModuleType], profile_id: str) -> None:
    expected = {"precision": profile_id}
    if profile_id == "w8a8":
        expected |= {"calibration_bins": 2048, "calibration_samples": 20}

    recipe = load_script("compile")

    assert recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID) == expected


def test_compile_rejects_an_undeclared_build_profile(load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValidationError, match="unknown build profile: w32a32"):
        recipe.component_parameters(recipe.MODEL_DIR, "w32a32", recipe.COMPONENT_ID)


@pytest.fixture
def accuracy_script(monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]) -> ModuleType:
    module = load_script("accuracy")
    # Uncompressed RLEs stand in for faster_coco_eval's compressed ones.
    monkeypatch.setattr(module.mask_util, "frPyObjects", lambda rles, height, width: rles)
    return module


def test_model_preserves_compilation_and_quality_settings(accuracy_script: ModuleType) -> None:
    model = load_metadata(MODEL_DIR)
    assert model["components"][0]["interface"]["format"] == "onnx"
    assert model["components"][0]["source"]["type"] == "conversion"
    assert model["architecture"]["id"] == "yolov8_seg"
    assert model["license"] == {
        "spdx": "AGPL-3.0-only",
        "redistribution": "restricted",
        "attribution": "YOLOv8 is developed by Ultralytics and distributed under AGPL-3.0.",
    }
    metric_names = {name for metrics in accuracy_script.METRICS.values() for name in metrics}
    for expected in load_model_tests(MODEL_DIR)["accuracy"].get("expected", {}).values():
        assert set(expected["coco-2017-val"]) == metric_names
    assert list(model["accuracy"]["datasets"]) == ["coco-2017-val"]
    assert model["reference_metrics"][0]["metrics"] == {"coco_mask_map": 0.408, "coco_box_map": 0.499}


@pytest.mark.parametrize(
    ("precision", "calibrates", "per_token"), [("w8a8", True, False), ("w8a16", False, True), ("w16a16", False, False)]
)
def test_quantization_calibrates_only_int8_activations(
    load_script: Callable[[str], ModuleType], precision: str, calibrates: bool, per_token: bool
) -> None:
    recipe = load_script("compile")

    recipe._quantization(precision, 2048 if calibrates else None)

    recipe.QuantizationParams.return_value.with_requantization_mode.assert_called_once_with(
        recipe.RequantizationMode.sima
    )
    arguments = recipe.QuantizationParams.call_args.kwargs
    calibration = recipe.HistogramMSEMethod.return_value if calibrates else recipe.SkipCalibration.return_value
    assert arguments["calibration_method"] is calibration
    assert arguments.get("per_token_quant", False) is per_token
    if calibrates:
        recipe.HistogramMSEMethod.assert_called_once_with(2048)


@pytest.mark.parametrize("precision", ["w16a16", "w8a16", "w8a8"])
def test_only_the_int8_build_quantizes_with_calibration_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
    precision: str,
) -> None:
    recipe = load_script("compile")
    parameters = {"precision": precision}
    if precision == "w8a8":
        parameters |= {"calibration_bins": 2048, "calibration_samples": 2}
    monkeypatch.setattr(recipe, "component_parameters", lambda model_dir, profile_id, component_id: parameters)
    monkeypatch.setattr(recipe, "calibration_images", lambda dataset, count: np.zeros((count, 640, 640, 3), np.float32))
    monkeypatch.setattr(recipe, "prepare_model", lambda source, output_dir: output_dir / "cut.onnx")

    with pytest.raises(RuntimeError, match="expected one MPK"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", precision, tmp_path / "coco.tgz")

    data = recipe.load_model.return_value.quantize.call_args.kwargs["calibration_data"]
    if precision == "w8a8":
        assert data is recipe.convert_data_generator_to_iterable.return_value
    else:
        assert data is None
