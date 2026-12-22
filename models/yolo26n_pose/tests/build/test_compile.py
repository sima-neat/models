from __future__ import annotations

import io
import json
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_utils.compile import audit_float32_single_mla_mpk

OPSET = onnx_opset_version()


@pytest.fixture
def labelled_coco(numbered_coco: Path, tmp_path: Path) -> Path:
    """numbered_coco with keypoint annotations that label a person in every cal2017 image except 14."""
    keypoints = {
        "images": [{"id": number, "file_name": f"{number:012d}.webp"} for number in range(21)],
        "annotations": [{"image_id": number, "num_keypoints": 0 if number == 14 else 3} for number in range(21)],
    }
    content = json.dumps(keypoints).encode()
    archive = tmp_path / "labelled.tgz"
    with tarfile.open(numbered_coco) as source, tarfile.open(archive, "w:gz") as stream:
        for member in source.getmembers():
            stream.addfile(member, source.extractfile(member))
        info = tarfile.TarInfo("mini/annotations/person_keypoints_cal2017.json")
        info.size = len(content)
        stream.addfile(info, io.BytesIO(content))

    return archive


def test_calibration_batch_holds_the_seeded_keypoint_labelled_images_without_the_compiler(
    labelled_coco: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    for name in [name for name in sys.modules if name.split(".")[0] in ("afe", "sima_utils")]:
        monkeypatch.setitem(sys.modules, name, None)

    images = load_script("calibration").prepare_calibration_data(labelled_coco, 20)

    assert images.shape == (20, 640, 640, 3) and images.dtype == np.float32
    # A seeded order of the 20 labelled cal2017 images, with no val2017 number (21 to 24). The plain draw's first
    # image, 14, has a person without labelled keypoints, so the pose draw leaves it out.
    centres = [15, 12, 7, 9, 13, 16, 0, 20, 17, 4, 18, 6, 19, 8, 11, 3, 5, 10, 1, 2]
    assert np.rint(images[:, 320, 320, 2] * 255).astype(int).tolist() == centres
    # Letterboxing scales each 6x4 image to 640x427: fill rows 105 and 533 border the first sample, red first as RGB.
    border = np.rint(images[0, [105, 106, 532, 533], 320] * 255).astype(int).tolist()
    assert border == [[114] * 3, [255, 0, centres[0]], [255, 0, centres[0]], [114] * 3]


def test_w8a8_quantizes_with_the_calibration_batch_at_the_model_input(
    labelled_coco: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    # model.yaml comments w8a8 out. quantize.py keeps its settings, so the test declares them.
    parameters = {"precision": "w8a8", "calibration_bins": 2048, "calibration_samples": 20}
    monkeypatch.setattr(recipe, "component_parameters", lambda *_: parameters)
    # The compiler's data wrappers pass the {input name: batch} mapping through, and the build stops at quantize.
    recipe.InputName.side_effect = str
    recipe.DataGenerator.side_effect = dict
    recipe.convert_data_generator_to_iterable.side_effect = dict
    quantize = recipe.load_model.return_value.quantize
    quantize.side_effect = RuntimeError("stop after quantize")

    with pytest.raises(RuntimeError, match="stop after quantize"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w8a8", labelled_coco)

    batches = quantize.call_args.kwargs["calibration_data"]
    assert list(batches) == ["images"]
    np.testing.assert_array_equal(batches["images"], recipe.prepare_calibration_data(labelled_coco, 20))


def test_calibration_requires_the_cal2017_keypoint_annotations(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
) -> None:
    calibration = load_script("calibration")
    (tmp_path / "cal2017").mkdir()
    (tmp_path / "cal2017" / "000000000001.jpg").write_bytes(b"x")

    with pytest.raises(ValueError, match="person_keypoints_cal2017.json"):
        calibration.calibration_names(tmp_path, 1)


def _source_graph(load_script: Callable[[str], ModuleType], constant_weight: bool = False) -> onnx.ModelProto:
    """Nine strided Convs at the Ultralytics head names, plus an unrelated output0 the cut drops."""
    surgery = load_script("surgery")
    helper = onnx.helper
    nodes, initializers = [], []
    for (name, head), shape in zip(surgery.HEADS.items(), surgery.OUTPUT_SHAPES.values()):
        stride = 640 // shape[2]
        weight = np.zeros((shape[1], 3, stride, stride), np.float32)
        if constant_weight and name == "bbox_0":
            nodes.append(helper.make_node("Constant", [], [f"{name}_w"], value=onnx.numpy_helper.from_array(weight)))
        else:
            initializers.append(onnx.numpy_helper.from_array(weight, f"{name}_w"))
        nodes.append(helper.make_node("Conv", ["images", f"{name}_w"], [head], strides=[stride, stride]))
    nodes.append(
        helper.make_node(
            "Constant", [], ["output0"], value=onnx.numpy_helper.from_array(np.zeros((1, 300, 57), np.float32))
        )
    )
    graph = helper.make_graph(
        nodes,
        "fixture",
        [helper.make_tensor_value_info("images", onnx.TensorProto.FLOAT, [1, 3, 640, 640])],
        [helper.make_tensor_value_info("output0", onnx.TensorProto.FLOAT, [1, 300, 57])],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])


def test_surgery_cuts_at_the_nine_raw_heads_in_order(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")
    source = tmp_path / "source.onnx"
    onnx.save(_source_graph(load_script), source)

    cut = onnx.load(surgery.prepare_model(source, tmp_path / "out"))

    outputs = {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in cut.graph.output}
    expected = [f"{name}_{i}" for name in ("bbox", "class_logit", "keypoint") for i in range(3)]
    assert list(outputs) == surgery.OUTPUTS == expected
    assert outputs == surgery.OUTPUT_SHAPES
    assert outputs["bbox_0"] == [1, 4, 80, 80] and outputs["class_logit_2"] == [1, 1, 20, 20]
    assert outputs["keypoint_1"] == [1, 51, 40, 40]
    assert surgery.HEADS["keypoint_2"] == "/model.23/one2one_cv4_kpts.2/Conv_output_0"
    assert [node.op_type for node in cut.graph.node] == ["Conv"] * 9


def test_surgery_requires_a_folded_source(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")
    source = tmp_path / "source.onnx"
    onnx.save(_source_graph(load_script, constant_weight=True), source)

    with pytest.raises(ValueError, match="after constant folding"):
        surgery.prepare_model(source, tmp_path / "out")


@pytest.mark.parametrize(
    ("profile_id", "calibrates", "per_token"), [("w8a8", True, False), ("w8a16", False, True), ("w16a16", False, False)]
)
def test_quantization_calibrates_only_int8_activations(
    load_script: Callable[[str], ModuleType], profile_id: str, calibrates: bool, per_token: bool
) -> None:
    quantize = load_script("quantize")
    recipe = load_script("compile")
    defines = sys.modules["afe.apis.defines"]
    parameters = recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID)

    quantize.quantization_config(parameters)

    arguments = defines.QuantizationParams.call_args.kwargs
    assert parameters.get("calibration_samples") == (20 if calibrates else None)
    calibration = defines.HistogramMSEMethod.return_value if calibrates else defines.SkipCalibration.return_value
    assert arguments["calibration_method"] is calibration
    assert arguments.get("per_token_quant", False) is per_token
    if calibrates:
        defines.HistogramMSEMethod.assert_called_once_with(2048)
        assert arguments["biascorr_type"] is defines.BiasCorrectionType.REGULAR


def test_a_failed_audit_publishes_no_mpk(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")

    def compile(output_path: str, log_level: int) -> None:
        # An MPK whose manifest has no MLA segment, as a fallback to the host would leave.
        manifest = b"{}"
        Path(output_path).mkdir()
        with tarfile.open(Path(output_path) / "model_mpk.tar.gz", "w:gz") as stream:
            info = tarfile.TarInfo("model_mpk.json")
            info.size = len(manifest)
            stream.addfile(info, io.BytesIO(manifest))

    recipe.load_model.return_value.quantize.return_value.compile.side_effect = compile

    with pytest.raises(RuntimeError, match="invalid MPK"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w16a16", None)

    assert list((tmp_path / "out" / "model").iterdir()) == []


def test_compiled_build_holds_one_audited_mpk(
    compiled: Path, model_dir: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    archives = sorted((compiled / "model").glob("*_mpk.tar.gz"))

    assert [archive.name for archive in archives] == [f"{model_dir.name}_{build_profile}_mpk.tar.gz"]
    surgery = load_script("surgery")
    audit_float32_single_mla_mpk(
        archives[0], {surgery.INPUT: surgery.INPUT_SHAPE}, list(surgery.OUTPUT_SHAPES.values())
    )
