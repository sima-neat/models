"""Checks of the conversion's interface, Caffe2 name mapping, checkpoint loading, network and ONNX comparison."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version

OPSET = onnx_opset_version()
# Blobs of SLOWFAST_4x16_R50.pkl that are not optimizer state: 110 convolution weights, the four tensors of the
# BatchNorm after each, and the projection's weight and bias.
CHECKPOINT_TENSORS = 552


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


def test_source_must_be_the_pinned_checkpoint(converter: ModuleType) -> None:
    zoo = "https://dl.fbaipublicfiles.com/pyslowfast/model_zoo/kinetics400"

    converter.validate_source({"uri": f"{zoo}/SLOWFAST_4x16_R50.pkl"})

    with pytest.raises(ValueError, match="SLOWFAST_4x16_R50.pkl"):
        converter.validate_source({"uri": f"{zoo}/SLOWFAST_8x8_R50.pkl"})


@pytest.mark.parametrize("case", ["valid", "names", "shape", "dtype", "opset"])
def test_validate_export_checks_the_fixed_interface(tmp_path: Path, case: str, converter: ModuleType) -> None:
    helper = onnx.helper
    interface = dict(converter.INTERFACE)
    names = list(interface)
    element = onnx.TensorProto.FLOAT16 if case == "dtype" else onnx.TensorProto.FLOAT
    if case == "names":
        names[0], names[1] = names[1], names[0]
    if case == "shape":
        interface["fast"] = [1, 3, 16, 224, 224]
    inputs = [helper.make_tensor_value_info(name, element, interface[name]) for name in names[:2]]
    output = helper.make_tensor_value_info("probabilities", onnx.TensorProto.FLOAT, interface["probabilities"])
    uniform = helper.make_tensor("uniform", onnx.TensorProto.FLOAT, [1, 400], [1 / 400] * 400)
    constant = helper.make_node("Constant", [], ["probabilities"], value=uniform)
    opset = OPSET + 1 if case == "opset" else OPSET
    model = helper.make_model(
        helper.make_graph([constant], "fixture", inputs, [output]), opset_imports=[helper.make_opsetid("", opset)]
    )
    path = tmp_path / "model.onnx"
    onnx.save(model, path)

    if case == "valid":
        converter.validate_export(path)
    else:
        with pytest.raises(ValueError):
            converter.validate_export(path)


@pytest.mark.parametrize(
    ("blob", "parameter"),
    [
        ("conv1_w", "s1.pathway0_stem.conv.weight"),
        ("t_res_conv1_bn_riv", "s1.pathway1_stem.bn.running_var"),
        ("t_pool1_subsample_w", "s1_fuse.conv_f2s.weight"),
        ("t_res2_2_branch2c_bn_subsample_bn_rm", "s2_fuse.bn.running_mean"),
        ("res4_5_branch2b_bn_s", "s4.pathway0_res5.branch2.b_bn.weight"),
        ("res2_0_branch1_bn_b", "s2.pathway0_res0.branch1_bn.bias"),
        ("t_res3_0_branch1_w", "s3.pathway1_res0.branch1.weight"),
        ("pred_w", "head.projection.weight"),
    ],
)
def test_caffe2_blobs_take_pyslowfast_parameter_names(converter: ModuleType, blob: str, parameter: str) -> None:
    assert converter.caffe2_name(blob) == parameter


def test_optimizer_state_is_left_out(converter: ModuleType) -> None:
    blobs = ["conv1_w_momentum", "lr", "model_iter", "conv1_w", "pred_b"]

    assert [converter.is_optimizer_state(blob) for blob in blobs] == [True, True, True, False, False]


@pytest.mark.parametrize("case", ["valid", "missing", "shape", "unknown"])
def test_checkpoint_state_fills_every_tensor_from_one_blob(converter: ModuleType, case: str) -> None:
    torch = pytest.importorskip("torch")
    expected = {"s1.pathway0_stem.conv.weight": torch.zeros(2, 3), "head.projection.bias": torch.zeros(4)}
    blobs = {"conv1_w": np.ones((2, 3)), "conv1_w_momentum": np.ones((2, 3)), "pred_b": np.ones(4)}
    if case == "missing":
        del blobs["pred_b"]
    if case == "shape":
        blobs["pred_b"] = np.ones(5)
    if case == "unknown":
        blobs["pred_x"] = np.ones(4)

    if case == "valid":
        state = converter.checkpoint_state(blobs, expected)
        assert sorted(state) == sorted(expected)
        assert all(bool((value == 1).all()) for value in state.values())
    else:
        with pytest.raises(ValueError):
            converter.checkpoint_state(blobs, expected)


def test_network_has_one_tensor_per_checkpoint_blob_and_returns_probabilities(converter: ModuleType) -> None:
    torch = pytest.importorskip("torch")
    network = converter.build_network()
    clips = [torch.randn(shape) for shape in converter.INPUTS.values()]

    with torch.inference_mode():
        probabilities = network(*clips)

    tensors = [name for name in network.state_dict() if not name.endswith("num_batches_tracked")]
    assert len(tensors) == CHECKPOINT_TENSORS
    assert list(probabilities.shape) == converter.OUTPUTS["probabilities"]
    assert float(probabilities.sum()) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("case", ["valid", "class_order"])
def test_convert_rejects_an_export_that_disagrees_with_pytorch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, converter: ModuleType, case: str
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")

    class Head(torch.nn.Module):
        """The pathways' means through a seeded projection; the class_order case reverses the classes in the export."""

        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(0)
            self.projection = torch.nn.Linear(6, converter.CLASSES)

        def forward(self, slow, fast):
            logits = self.projection(torch.cat([slow.mean((2, 3, 4)), fast.mean((2, 3, 4))], 1))
            if case == "class_order" and torch.onnx.is_in_onnx_export():
                logits = logits.flip(1)
            return logits.softmax(1)

    monkeypatch.setattr(converter, "build_network", lambda: Head().eval())
    monkeypatch.setattr(converter, "load_checkpoint", lambda network, checkpoint: network)

    if case == "valid":
        assert converter.convert(tmp_path / "checkpoint.pkl", tmp_path / "out") == tmp_path / "out" / "model.onnx"
    else:
        with pytest.raises(AssertionError, match="Not equal to tolerance"):
            converter.convert(tmp_path / "checkpoint.pkl", tmp_path / "out")


def test_converted_model_has_the_declared_interface(converted: Path, converter: ModuleType) -> None:
    converter.validate_export(converted)
