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
from model_registry.errors import ValidationError
from model_registry.model import load_model
from model_utils.compile import audit_float32_single_mla_mpk
from onnx import helper, numpy_helper

OPSET = onnx_opset_version()
# Limits on the 5 fidelity people. The values in the comments are what w16a16 lost in CI on Model Compiler 3.0.1.0,
# at commit c15529fa, and a local compile matched them. At the 1.25 crop CI measured three times the local landmark
# presence error, so each limit allows at least nine times the loss (1 - cosine) or error, rounded to two decimals,
# and landmark presence's is at least 0.05.
# A cosine follows an output's large values and ignores the scale of a single value, so the pose presence and the
# sigmoid of the landmark logits get a ceiling on their error instead. Visibility's is on its mean error: w16a16
# moves one landmark's visibility by 0.28, so a ceiling on its largest error would pass any change.
FIDELITY_FLOORS = {"Identity": 0.97, "Identity_4": 0.98}  # cosine 0.9971 and 0.9982
MAX_ERRORS = {"pose_presence_logit.probability": 0.27, "Identity.landmark_presence": 0.05}  # 0.029 and 0.0028
MEAN_ERRORS = {"Identity.visibility": 0.26}  # mean error 0.028


def _source_graph(channel_pads: tuple[str, ...], case: str = "valid") -> onnx.ModelProto:
    """The tf2onnx export's interface: three channel Pads and a spatial Pad on the kept outputs, two outputs to drop."""
    rng = np.random.RandomState(0)
    nodes = [helper.make_node("Transpose", ["input_1"], ["nchw"], perm=[0, 3, 1, 2])]
    initializers = []

    def constant(name, value):
        initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def pad(name, pads, **attributes):
        nodes.append(
            helper.make_node("Pad", ["nchw", constant(f"{name}_pads", np.array(pads, np.int64))], [name], **attributes)
        )

    def head(name, value, channels, size):
        nodes.append(helper.make_node("GlobalAveragePool", [value], [f"{name}_pool"]))
        nodes.append(helper.make_node("Flatten", [f"{name}_pool"], [f"{name}_flat"]))
        weight = constant(f"{name}_weight", rng.uniform(-1, 1, (channels, size)).astype(np.float32))
        nodes.append(helper.make_node("MatMul", [f"{name}_flat", weight], [f"{name}_out"]))
        return f"{name}_out"

    added = [1, 2, 0 if case == "two_channel_pads" else 3]
    for name, count in zip(channel_pads, added, strict=True):
        # The first Pad names its default mode, which the rewrite accepts.
        mode = "reflect" if case == "reflect" else "constant"
        pad(name, [0, 0, 0, 0, 0, count, 0, 0], **({"mode": mode} if name == channel_pads[0] else {}))
    pad("spatial", [0, 0, 1, 1, 0, 0, 1, 1])
    landmarks = head("landmarks", channel_pads[0], 4, 195)
    nodes.append(helper.make_node("Identity", [landmarks], ["Identity"]))
    activation = "Relu" if case == "wrong_activation" else "Sigmoid"
    nodes.append(helper.make_node(activation, [head("presence", channel_pads[1], 5, 1)], ["pose_score"]))
    shape = constant("pose_shape", np.array([1, 1], np.int64))
    if case == "no_reshape":
        nodes.append(helper.make_node("Identity", ["pose_score"], ["Identity_1"]))
    else:
        nodes.append(helper.make_node("Reshape", ["pose_score", shape], ["Identity_1"]))
    world = [head("world", channel_pads[2], 3 + added[2], 117), head("spatial_world", "spatial", 3, 117)]
    nodes.append(helper.make_node("Add", world, ["Identity_4"]))
    nodes.append(helper.make_node("ReduceMean", ["input_1"], ["Identity_2"], axes=[3]))
    nodes.append(
        helper.make_node(
            "Constant", [], ["Identity_3"], value=numpy_helper.from_array(np.zeros((1, 64, 64, 39), np.float32))
        )
    )
    input_shape = [1, 256, 256, 4] if case == "input_shape" else [1, 256, 256, 3]
    outputs = {
        "Identity": [1, 195],
        "Identity_1": [1, 1],
        "Identity_2": [1, 256, 256, 1],
        "Identity_3": [1, 64, 64, 39],
        "Identity_4": [1, 117],
    }
    graph = helper.make_graph(
        nodes,
        "fixture",
        [helper.make_tensor_value_info("input_1", onnx.TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in outputs.items()],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=8)


@pytest.fixture
def source(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> Path:
    path = tmp_path / "model.onnx"
    onnx.save(_source_graph(load_script("surgery").CHANNEL_PADS), path)
    return path


@pytest.fixture
def cut_graph(tmp_path: Path, source: Path, load_script: Callable[[str], ModuleType]) -> Path:
    """The source cut by surgery.py, which is what the conversion publishes and compile.py receives."""
    return load_script("surgery").prepare_model(source, tmp_path / "out")


def test_crop_square_scales_the_longer_box_side_by_1_65_around_its_center_and_rejects_an_empty_box(
    load_script: Callable[[str], ModuleType],
) -> None:
    calibration = load_script("calibration")

    # A 40x80 box at (100, 50) centers on (120, 90). Its square is 132 px, from (54, 24).
    assert calibration.crop_square([100.0, 50.0, 40.0, 80.0]) == (54.0, 24.0, 132.0)
    assert calibration.crop_square([0.0, 0.0, 200.0, 20.0]) == (-65.0, -155.0, 330.0)
    with pytest.raises(ValueError, match="empty person box"):
        calibration.crop_square([5.0, 5.0, 0.0, 0.0])


def test_crop_puts_the_square_corners_on_the_input_corners(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (300, 400, 3), dtype=np.uint8)

    pixels = calibration.crop(image, 10.0, 20.0, 256.0)

    assert (pixels.shape, pixels.dtype) == ((256, 256, 3), np.float32)
    np.testing.assert_allclose(pixels, image[20:276, 10:266] / np.float32(255), atol=1e-6)


def test_crop_scales_bilinearly_and_repeats_the_image_edge_outside_it(load_script: Callable[[str], ModuleType]) -> None:
    calibration = load_script("calibration")
    # Even columns hold 0 and odd columns 200.
    image = np.repeat((np.arange(200) % 2 * 200).astype(np.uint8)[None, :, None], 3, axis=2).repeat(300, axis=0)

    # A 384 px square: input column u reads image column 1.5u, halfway between two columns for odd u, and columns
    # past 199 repeat the edge.
    pixels = calibration.crop(image, 0.0, 0.0, 384.0) * 255

    np.testing.assert_allclose(pixels[0, [0, 1, 2, 3], 0], [0, 100, 200, 100], atol=1)
    np.testing.assert_allclose(pixels[:, 133:, :], 200, atol=1e-3)


def _coco_archive(path: Path) -> None:
    """cal2017 and val2017 splits of four 64x64 images each, image i filled with 10 * i in cal2017 and 200 in
    val2017. In each split images 0-2 hold one labelled person, image 2 also a crowd and image 3 only an unlabelled
    person. Every box is 32x32 inside its image, so a person's crop is its image's fill."""
    import cv2

    files = {}
    for split in ("cal2017", "val2017"):
        annotations = []
        for index in range(4):
            fill = 10 * index if split == "cal2017" else 200
            files[f"coco/{split}/{index:012d}.jpg"] = cv2.imencode(".jpg", np.full((64, 64, 3), fill, np.uint8))[1]
            person = {"id": 10 * index, "image_id": index, "bbox": [16.0, 16.0, 32.0, 32.0], "iscrowd": 0}
            annotations.append({**person, "num_keypoints": 0 if index == 3 else 5})
            if index == 2:
                annotations.append({**person, "id": 21, "iscrowd": 1, "num_keypoints": 5})
        files[f"coco/annotations/person_keypoints_{split}.json"] = json.dumps(
            {
                "images": [{"id": index, "file_name": f"{index:012d}.jpg"} for index in range(4)],
                "annotations": annotations,
            }
        ).encode()
    with tarfile.open(path, "w:gz") as stream:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            stream.addfile(info, io.BytesIO(bytes(content)))


def test_calibration_draws_a_seeded_sample_of_labelled_cal2017_people(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    archive = tmp_path / "coco.tgz"
    _coco_archive(archive)

    people = calibration.calibration_people(archive, 2)

    assert people == calibration.calibration_people(archive, 2)
    assert len({person["id"] for person in people}) == 2
    assert {person["id"] for person in calibration.calibration_people(archive, 3)} == {0, 10, 20}
    with pytest.raises(ValueError, match="cannot select 4 calibration people from 3 labelled cal2017 people"):
        calibration.calibration_people(archive, 4)


def test_calibration_crops_each_person_from_its_cal2017_image(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    archive = tmp_path / "coco.tgz"
    _coco_archive(archive)
    people = calibration.calibration_people(archive, 3)

    images = calibration.prepare_calibration_data(archive, 3)

    assert (images.shape, images.dtype) == ((3, 256, 256, 3), np.float32)
    # Each crop is its person's cal2017 image, never the val2017 image of the same name.
    for person, pixels in zip(people, images):
        np.testing.assert_allclose(pixels, person["image_id"] * 10 / 255, atol=1e-6)


def test_fidelity_takes_labelled_cal2017_people_from_an_offset_in_a_seeded_order(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    archive = tmp_path / "coco.tgz"
    _coco_archive(archive)

    people = calibration.fidelity_people(archive, 7, 1, 2)

    order = [person["id"] for person in calibration.fidelity_people(archive, 7, 0, 3)]
    assert [person["id"] for person in people] == order[1:]
    assert sorted(order) == [0, 10, 20]
    with pytest.raises(ValueError, match="the selection needs 4 people, and .* labels 3 in cal2017"):
        calibration.fidelity_people(archive, 7, 1, 3)


def test_fidelity_samples_are_the_declared_selection_cropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    archive = tmp_path / "coco.tgz"
    _coco_archive(archive)
    selection = load_model(calibration.MODEL_DIR)["numerical_fidelity"]["selection"]
    selections = []

    def fidelity_people(dataset: Path, seed: int, offset: int, count: int) -> list[dict]:
        selections.append((dataset, seed, offset, count))
        return [{"file_name": "000000000002.jpg", "bbox": [16.0, 16.0, 32.0, 32.0]}]

    monkeypatch.setattr(calibration, "fidelity_people", fidelity_people)

    samples = calibration.fidelity_samples(archive)

    assert selections == [(archive, selection["seed"], selection["offset"], selection["samples"])]
    assert (samples.shape, samples.dtype) == ((1, 256, 256, 3), np.float32)
    np.testing.assert_allclose(samples, 20 / 255, atol=1e-6)


def test_surgery_keeps_three_outputs_and_turns_channel_pads_into_identity_convolutions(
    tmp_path: Path, source: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")

    prepared = onnx.load(surgery.prepare_model(source, tmp_path / "out"))

    outputs = {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in prepared.graph.output}
    assert list(outputs) == surgery.OUTPUTS == ["Identity", "pose_presence_logit", "Identity_4"]
    assert outputs == {"Identity": [1, 195], "pose_presence_logit": [1, 1], "Identity_4": [1, 117]}
    reshape = next(node for node in prepared.graph.node if "pose_presence_logit" in node.output)
    assert reshape.op_type == "Reshape" and reshape.input[0] == "presence_out"
    assert all(node.op_type != "Sigmoid" for node in prepared.graph.node)
    assert not {"ReduceMean", "Constant"} & {node.op_type for node in prepared.graph.node}
    weights = {value.name: numpy_helper.to_array(value) for value in prepared.graph.initializer}
    convolutions = [node for node in prepared.graph.node if node.op_type == "Conv"]
    assert [weights[node.input[1]].shape for node in convolutions] == [(4, 3, 1, 1), (5, 3, 1, 1), (6, 3, 1, 1)]
    for node in convolutions:
        weight = weights[node.input[1]][:, :, 0, 0]
        np.testing.assert_array_equal(weight, np.eye(*weight.shape, dtype=np.float32))
    (spatial,) = [node for node in prepared.graph.node if node.op_type == "Pad"]
    assert weights[spatial.input[1]].tolist() == [0, 0, 1, 1, 0, 0, 1, 1]


def test_inference_constants_match_the_converted_graph(load_script: Callable[[str], ModuleType]) -> None:
    surgery, model = load_script("surgery"), load_script("inference").BlazeposeGhumHeavy

    assert surgery.INPUT_SHAPE == [1, model.INPUT_SIZE, model.INPUT_SIZE, 3]
    assert model.OUTPUT_SIZES == tuple(int(np.prod(shape)) for shape in surgery.OUTPUT_SHAPES.values())


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("two_channel_pads", "channel_padding_2/Pad does not append channels"),
        ("reflect", "does not pad with zeros"),
        ("input_shape", "inputs"),
        ("no_reshape", "Reshape"),
        ("wrong_activation", "Sigmoid"),
    ],
)
def test_surgery_rejects_an_unexpected_graph(
    tmp_path: Path, case: str, match: str, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    path = tmp_path / "model.onnx"
    onnx.save(_source_graph(surgery.CHANNEL_PADS, case), path)

    with pytest.raises(ValueError, match=match):
        surgery.prepare_model(path, tmp_path / "out")


def test_rewrite_check_rejects_a_graph_that_changes_an_output(
    tmp_path: Path, source: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    prepared = onnx.load(surgery.prepare_model(source, tmp_path / "out"))
    weight = next(value for value in prepared.graph.initializer if value.name.endswith("/identity_weight"))
    weight.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(weight) * 1.01, weight.name))
    changed = tmp_path / "changed.onnx"
    onnx.save(prepared, changed)

    with pytest.raises(RuntimeError, match="prepared output Identity differs"):
        surgery.validate_rewrite(source, changed)


class Quantized:
    """Stands in for the compiler's quantized model: execute returns the source's outputs, in the offsets' order,
    plus an offset each."""

    def __init__(self, source: Path, offsets: dict[str, float]) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
        self.offsets = offsets

    def execute(self, inputs, use_jax):
        (sample,) = inputs.values()
        values = self.session.run(list(self.offsets), {"input_1": sample})
        return [value + offset for value, offset in zip(values, self.offsets.values())]


def test_fidelity_pairs_each_output_of_the_converted_graph_with_the_quantized_one(
    cut_graph: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    # The real numpy and InputName, so the comparison runs; the conftest replaces the compiler's packages.
    recipe.InputName = str
    offsets = {"Identity": 0.5, "pose_presence_logit": 0.01, "Identity_4": 0.02}
    samples = np.random.RandomState(0).uniform(0, 1, (2, 256, 256, 3)).astype(np.float32)

    compared = recipe.fidelity_pairs(cut_graph, Quantized(cut_graph, offsets), samples)

    declared = load_model(recipe.MODEL_DIR)["numerical_fidelity"]["outputs"]
    assert [list(pairs) for pairs in compared] == [declared] * 2
    for pairs in compared:
        for name in recipe.OUTPUTS:
            expected, actual = pairs[name]
            assert expected.shape == actual.shape == tuple(recipe.OUTPUT_SHAPES[name])
            np.testing.assert_allclose(actual - expected, offsets[name], atol=1e-5)
        logits = pairs["pose_presence_logit"]
        np.testing.assert_allclose(pairs["pose_presence_logit.probability"], [1 / (1 + np.exp(-x)) for x in logits])
        for name, channel in recipe.LANDMARK_SCORES.items():
            records = [value.reshape(39, 5)[:33, channel] for value in pairs["Identity"]]
            np.testing.assert_allclose(pairs[name], [1 / (1 + np.exp(-value)) for value in records], rtol=1e-6)


def test_fidelity_rejects_quantized_outputs_out_of_order(
    cut_graph: Path, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    recipe.InputName = str
    samples = np.zeros((1, 256, 256, 3), np.float32)
    reordered = Quantized(cut_graph, {"Identity_4": 0, "Identity": 0, "pose_presence_logit": 0})

    with pytest.raises(RuntimeError, match="do not follow"):
        recipe.fidelity_pairs(cut_graph, reordered, samples)


@pytest.mark.parametrize("change", [-1.0, 0.0])
def test_landmark_score_limits_fail_negated_or_zeroed_logits(
    load_script: Callable[[str], ModuleType], change: float
) -> None:
    recipe = load_script("compile")
    # The smallest logits of a visible landmark, about 5, as on the fidelity people.
    identity = np.tile([128.0, 128.0, 0.0, 5.0, 5.0], 39)[None].astype(np.float32)
    broken = identity.reshape(39, 5).copy()
    broken[:, 3:] *= change

    expected, actual = recipe.landmark_scores(identity), recipe.landmark_scores(broken.reshape(1, 195))

    errors = {name: np.abs(actual[name] - expected[name]) for name in recipe.LANDMARK_SCORES}
    assert all(errors[name].max() > limit for name, limit in MAX_ERRORS.items() if name in errors)
    assert all(errors[name].mean() > limit for name, limit in MEAN_ERRORS.items())


def _audit(archive: Path, surgery: ModuleType) -> None:
    audit_float32_single_mla_mpk(
        archive, {surgery.INPUT: surgery.INPUT_SHAPE}, [surgery.OUTPUT_SHAPES[name] for name in surgery.OUTPUTS]
    )


def _mpk_manifest() -> dict:
    """The plugin chain of the compiled MPK: a cast of the frame, the MLA, then slices and casts per output."""
    return {
        "input_nodes": [{"name": "input_1", "size": 1 * 256 * 256 * 3 * 4}],
        "plugins": [
            {"sequence": 1, "processor": "EV74", "config_params": {"kernel": "cast_transform"}},
            {"sequence": 2, "processor": "MLA", "config_params": {}},
            {"sequence": 3, "processor": "EV74", "config_params": {"kernel": "cast_transform"}},
            {
                "sequence": 4,
                "processor": "EV74",
                "config_params": {"kernel": "pass_through"},
                "output_nodes": [{"size": size * 4} for size in (195, 1, 117)],
            },
        ],
    }


def _write_mpk(path: Path, manifest: dict) -> None:
    with tarfile.open(path, "w:gz") as stream:
        for name, content in (("model.elf", b"elf"), ("model_mpk.json", json.dumps(manifest).encode())):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            stream.addfile(info, io.BytesIO(content))


@pytest.mark.parametrize("case", ["valid", "two_mla", "host", "input", "reordered"])
def test_mpk_audit_requires_one_mla_segment_and_the_declared_interface(
    tmp_path: Path, case: str, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    manifest = _mpk_manifest()
    plugins = manifest["plugins"]
    if case == "two_mla":
        plugins.insert(2, {"sequence": 2, "processor": "MLA", "config_params": {}})
    elif case == "host":
        plugins.insert(2, {"sequence": 2, "processor": "A65", "config_params": {}})
    elif case == "input":
        manifest["input_nodes"][0]["size"] //= 2
    elif case == "reordered":
        outputs = plugins[-1]["output_nodes"]
        outputs[0], outputs[2] = outputs[2], outputs[0]
    archive = tmp_path / "model_mpk.tar.gz"
    _write_mpk(archive, manifest)

    if case == "valid":
        _audit(archive, surgery)
    else:
        with pytest.raises(RuntimeError):
            _audit(archive, surgery)


@pytest.mark.parametrize("profile_id", ["w16a16", "w8a8"])
def test_compile_reads_the_declared_build_parameters(load_script: Callable[[str], ModuleType], profile_id: str) -> None:
    recipe = load_script("compile")
    expected = {"precision": profile_id}
    if profile_id == "w8a8":
        expected |= {"calibration_bins": 2048, "calibration_samples": 20}

    assert recipe.component_parameters(recipe.MODEL_DIR, profile_id, recipe.COMPONENT_ID) == expected


def test_compile_rejects_an_undeclared_build_profile(tmp_path: Path, load_script: Callable[[str], ModuleType]) -> None:
    recipe = load_script("compile")

    with pytest.raises(ValidationError, match="unknown build profile: w32a32"):
        recipe.compile_model(Path("model.onnx"), tmp_path / "out", "w32a32", None, tmp_path)

    assert not (tmp_path / "out").exists()


def _stop_after_quantize(recipe: ModuleType) -> None:
    """The compiler's data wrappers pass the {input name: batch} mapping through; the build stops at quantize."""
    sys.modules["afe.apis.defines"].InputName.side_effect = str
    sys.modules["sima_utils.data.data_generator"].DataGenerator.side_effect = dict
    sys.modules["afe.core.utils"].convert_data_generator_to_iterable.side_effect = dict
    recipe.load_model.return_value.quantize.side_effect = RuntimeError("stop after quantize")


@pytest.mark.parametrize("precision", ["w16a16", "w8a8"])
def test_only_a_calibrating_profile_quantizes_with_calibration_data_and_requires_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], precision: str
) -> None:
    recipe = load_script("compile")
    parameters = {"precision": precision}
    if precision == "w8a8":
        parameters |= {"calibration_bins": 2048, "calibration_samples": 2}
    monkeypatch.setattr(recipe, "component_parameters", lambda model_dir, profile_id, component_id: parameters)
    crops = np.zeros((2, 256, 256, 3), np.float32)
    monkeypatch.setattr(recipe, "prepare_calibration_data", lambda dataset, count: crops)
    _stop_after_quantize(recipe)

    with pytest.raises(RuntimeError, match="stop after quantize"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", precision, tmp_path / "coco.tgz", tmp_path)

    calibration_data = recipe.load_model.return_value.quantize.call_args.kwargs["calibration_data"]
    if precision == "w8a8":
        assert list(calibration_data) == ["input_1"]
        assert calibration_data["input_1"] is crops
        with pytest.raises(ValueError, match="requires --dataset"):
            recipe.compile_model(tmp_path / "model.onnx", tmp_path / "other", precision, None, tmp_path)
    else:
        assert calibration_data is None


@pytest.mark.parametrize("precision", ["w16a16", "w8a8"])
def test_quantization_calibrates_only_int8_activations(
    load_script: Callable[[str], ModuleType], precision: str
) -> None:
    quantize = load_script("quantize")
    defines = sys.modules["afe.apis.defines"]

    quantize.quantization_config({"precision": precision, "calibration_bins": 2048})

    method = defines.HistogramMSEMethod.return_value if precision == "w8a8" else defines.SkipCalibration.return_value
    assert defines.QuantizationParams.call_args.kwargs["calibration_method"] is method
    if precision == "w8a8":
        defines.HistogramMSEMethod.assert_called_once_with(2048)


def test_quantization_rejects_an_unsupported_precision(load_script: Callable[[str], ModuleType]) -> None:
    with pytest.raises(ValueError, match="unsupported precision"):
        load_script("quantize").quantization_config({"precision": "w8a16"})


@pytest.mark.parametrize("stage", ["quantize", "compile"])
def test_compiler_calls_log_at_the_recipe_level_and_fail_the_build_on_system_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], stage: str
) -> None:
    recipe = load_script("compile")
    monkeypatch.setattr(recipe, "fidelity_samples", lambda dataset: np.zeros((1, 256, 256, 3), np.float32))
    monkeypatch.setattr(recipe, "fidelity_pairs", lambda source, quantized, samples: [])
    monkeypatch.setattr(recipe, "write_fidelity_report", lambda *args, **kwargs: None)
    quantize = recipe.load_model.return_value.quantize
    failing = quantize if stage == "quantize" else quantize.return_value.compile
    # The Model Compiler can stop a failed step with SystemExit(), which would exit with status 0.
    failing.side_effect = SystemExit()

    with pytest.raises(RuntimeError, match="Model Compiler exited before the build finished"):
        recipe.compile_model(tmp_path / "model.onnx", tmp_path / "out", "w16a16", None, tmp_path)

    assert failing.call_args.kwargs["log_level"] == recipe.compiler_log_level()
    assert list((tmp_path / "out" / "model").iterdir()) == []


def test_compiled_build_holds_the_audited_mpk_that_follows_the_converted_graph(
    compiled: Path, build_profile: str, load_script: Callable[[str], ModuleType]
) -> None:
    recipe = load_script("compile")
    (archive,) = (compiled / "model").glob("*_mpk.tar.gz")
    assert archive.name == f"blazepose_ghum_heavy_{build_profile}_mpk.tar.gz"
    _audit(archive, load_script("surgery"))
    fidelity = json.loads((compiled / "fidelity.json").read_text(encoding="utf-8"))
    metrics = {metric["name"]: metric for metric in fidelity["metrics"]}
    assert list(metrics) == [*recipe.OUTPUTS, "pose_presence_logit.probability", *recipe.LANDMARK_SCORES]
    cosines = {name: metrics[name]["cosine_similarity"] for name in FIDELITY_FLOORS}
    assert all(cosines[name] >= floor for name, floor in FIDELITY_FLOORS.items()), cosines
    errors = {name: metrics[name]["max_absolute_error"] for name in MAX_ERRORS}
    assert all(errors[name] <= ceiling for name, ceiling in MAX_ERRORS.items()), errors
    errors = {name: metrics[name]["mean_absolute_error"] for name in MEAN_ERRORS}
    assert all(errors[name] <= ceiling for name, ceiling in MEAN_ERRORS.items()), errors
