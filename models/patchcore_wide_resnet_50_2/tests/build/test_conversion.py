"""Checks of the conversion's source, the export interface, the comparison with the reference network, and the
converted graph."""

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model as load_metadata
from model_utils.onnx_graph import synthetic_input, validate_export

OPSET = onnx_opset_version()
MODEL_DIR = Path(__file__).resolve().parents[2]


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


@pytest.fixture
def surgery(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("surgery")


@pytest.fixture
def helpers(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("utils.convert_helpers")


def interface_fixture(surgery: ModuleType, case: str) -> onnx.ModelProto:
    """A graph with the declared interface, or one broken in the named way; the output is a constant."""
    helper = onnx.helper
    shapes = {name: list(shape) for name, shape in surgery.INTERFACE.items()}
    names = list(shapes)
    if case == "name":
        names[1] = "features"
    elif case == "shape":
        shapes["patch_features"][1] = surgery.FEATURES - 1
    values = [
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
        for name, shape in zip(names, shapes.values())
    ]
    if case == "dtype":
        values[0].type.tensor_type.elem_type = onnx.TensorProto.DOUBLE
    output_shape = list(shapes.values())[1]
    constant = helper.make_tensor(values[1].name, onnx.TensorProto.FLOAT, output_shape, np.zeros(output_shape).ravel())
    node = helper.make_node("Constant", [], [values[1].name], value=constant)
    graph = helper.make_graph([node], "fixture", values[:1], values[1:])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET + 1 if case == "opset" else OPSET)])


@pytest.mark.parametrize("case", ["valid", "opset", "name", "dtype", "shape"])
def test_fixed_onnx_interface(tmp_path: Path, case: str, surgery: ModuleType) -> None:
    path = tmp_path / "model.onnx"
    onnx.save(interface_fixture(surgery, case), path)
    inputs = {surgery.INPUT: surgery.INTERFACE[surgery.INPUT]}
    outputs = {name: surgery.INTERFACE[name] for name in surgery.OUTPUTS}

    if case == "valid":
        validate_export(path, inputs, outputs)
    else:
        with pytest.raises(ValueError):
            validate_export(path, inputs, outputs)


def test_source_must_be_the_hugging_face_file_set(converter: ModuleType) -> None:
    model = load_metadata(MODEL_DIR)

    converter.validate_source(model["conversion"]["default"]["source"])

    with pytest.raises(ValueError, match="Hugging Face file set"):
        converter.validate_source({"type": "file", "uri": "https://example.com/wide_resnet50_2-95faca4d.pth"})


@pytest.mark.parametrize("case", ["valid", "architecture", "classes", "weights"])
def test_config_must_name_the_torchvision_imagenet_weights(
    tmp_path: Path, case: str, converter: ModuleType, helpers: ModuleType
) -> None:
    declared = (converter.ARCHITECTURE, converter.CLASSES, converter.WEIGHTS_TAG)
    config = {"architecture": "wide_resnet50_2", "num_classes": 1000, "pretrained_cfg": {"tag": "tv_in1k"}}
    if case == "architecture":
        config["architecture"] = "resnet50"
    elif case == "classes":
        config["num_classes"] = 11821
    elif case == "weights":
        # timm's torchvision IMAGENET1K_V2 weights, which the Apps example's memory banks were not built with.
        config["pretrained_cfg"]["tag"] = "tv2_in1k"
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    if case == "valid":
        helpers.validate_config(tmp_path, *declared)
    else:
        with pytest.raises(ValueError, match="config.json declares"):
            helpers.validate_config(tmp_path, *declared)


@pytest.mark.parametrize("case", ["valid", "shape", "nan", "different"])
def test_output_comparison_rejects_shape_nan_and_a_difference(
    case: str, converter: ModuleType, helpers: ModuleType
) -> None:
    expected = np.random.default_rng(0).random(helpers.INTERFACE["patch_features"], dtype=np.float32)
    actual, error = {
        "valid": (expected + 1e-6, None),
        "shape": (expected[:, :1], ValueError),
        "nan": (np.full_like(expected, np.nan), ValueError),
        "different": (expected + 2 * converter.TOLERANCE, AssertionError),
    }[case]

    if error is None:
        assert helpers.require_matching_features(expected, actual, atol=converter.TOLERANCE) == pytest.approx(
            1e-6, abs=1e-6
        )
    else:
        with pytest.raises(error):
            helpers.require_matching_features(expected, actual, atol=converter.TOLERANCE)


def test_the_rebuilt_network_equals_anomalibs_patchcore_embedding(
    converter: ModuleType, surgery: ModuleType, tmp_path: Path
) -> None:
    """surgery.py's network against convert.py's timm and anomalib reference, on timm's wide_resnet50_2 with seeded
    random weights, as the checkpoint is not in the repository."""
    torch = pytest.importorskip("torch")
    timm = pytest.importorskip("timm")
    safetensors = pytest.importorskip("safetensors.torch")
    torch.manual_seed(0)
    model = timm.create_model("wide_resnet50_2", pretrained=False, num_classes=1000).eval()
    # Random batch-norm statistics, so the test does not pass with an identity normalization.
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.uniform_(-0.5, 0.5)
                module.running_var.uniform_(0.5, 1.5)
    checkpoint = tmp_path / "model.safetensors"
    safetensors.save_file({name: value.contiguous() for name, value in model.state_dict().items()}, checkpoint)
    pixels = torch.from_numpy(synthetic_input(123, surgery.INTERFACE[surgery.INPUT]))

    with torch.inference_mode():
        rebuilt = surgery.load_network(checkpoint)(pixels)
        expected = converter.reference_features(checkpoint)(pixels)

    assert list(rebuilt.shape) == surgery.INTERFACE["patch_features"]
    np.testing.assert_allclose(rebuilt.numpy(), expected.numpy(), rtol=1e-4, atol=1e-4)


def test_converted_graph_keeps_the_interface_and_gives_varied_patch_features(
    converted: Path, surgery: ModuleType
) -> None:
    import onnxruntime as ort

    model = onnx.load(converted)
    image = synthetic_input(0, surgery.INTERFACE[surgery.INPUT])
    session = ort.InferenceSession(str(converted), providers=["CPUExecutionProvider"])

    (features,) = session.run(list(surgery.OUTPUTS), {surgery.INPUT: image})

    validate_export(
        converted,
        {surgery.INPUT: surgery.INTERFACE[surgery.INPUT]},
        {name: surgery.INTERFACE[name] for name in surgery.OUTPUTS},
    )
    assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", OPSET)]
    # The cut ends at layer3: no layer4, pooling to a vector, or classifier remain.
    assert {node.op_type for node in model.graph.node}.isdisjoint({"Gemm", "GlobalAveragePool", "Flatten"})
    assert np.isfinite(features).all() and features.min() >= 0
    assert np.std(features[0].reshape(surgery.FEATURES, -1), axis=1).mean() > 0
