"""convert.py exports LeRobot's policy with its normalization; compiler rewrites belong to surgery.py."""

from pathlib import Path

import numpy as np
import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model
from onnx import helper


def test_source_is_the_pinned_checkpoint_with_its_processors(model_dir, load_script):
    converter = load_script("convert")
    source = load_model(model_dir)["conversion"]["default"]["source"]

    converter.validate_source(source)

    with pytest.raises(ValueError, match="file set"):
        converter.validate_source({**source, "files": source["files"][:-1]})


def _interface_model(shapes: dict[str, list[int]], opset: int) -> onnx.ModelProto:
    inputs = [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shapes[name]) for name in ("image", "state")]
    output = helper.make_tensor_value_info("actions", onnx.TensorProto.FLOAT, shapes["actions"])
    nodes = [
        helper.make_node("ReduceMean", ["image"], ["pixel"], keepdims=0),
        helper.make_node("ReduceMean", ["state"], ["joint"], keepdims=0),
        helper.make_node("Add", ["pixel", "joint"], ["sum"]),
        helper.make_node("Expand", ["sum", "shape"], ["actions"]),
    ]
    shape = helper.make_tensor("shape", onnx.TensorProto.INT64, [3], shapes["actions"])
    graph = helper.make_graph(nodes, "act", inputs, [output], [shape])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({}, None),
        ({"state": [1, 7]}, "unexpected state"),
        ({"actions": [1, 50, 14]}, "unexpected actions"),
    ],
    ids=["valid", "state-size", "chunk-length"],
)
def test_validate_export_checks_the_interface(load_script, tmp_path, change, message):
    converter = load_script("convert")
    path = tmp_path / "model.onnx"
    onnx.save(_interface_model({**converter.INTERFACE, **change}, onnx_opset_version()), path)

    if message is None:
        converter.validate_export(path)
    else:
        with pytest.raises(ValueError, match=message):
            converter.validate_export(path)


def test_upstream_module_normalizes_as_lerobot_does(load_script):
    torch = pytest.importorskip("torch")
    converter = load_script("convert")
    eps = 1e-8
    stats = {}
    for key, size, shape in ((converter.CAMERA, 3, (3, 1, 1)), (converter.STATE, 14, (14,)), ("action", 14, (14,))):
        stats[f"{key}.mean"] = np.linspace(-1, 1, size, dtype=np.float32).reshape(shape)
        stats[f"{key}.std"] = np.linspace(0.1, 0.5, size, dtype=np.float32).reshape(shape)
    seen = {}

    class Model(torch.nn.Module):
        def forward(self, batch):
            seen.update(batch)
            return torch.ones(1, 100, 14), None

    image, state = (torch.from_numpy(value) for value in converter.sample_inputs(0))

    actions = converter.upstream_module(type("Policy", (), {"model": Model()})(), stats, eps)(image, state)

    image_stats = [torch.from_numpy(stats[f"{converter.CAMERA}.{name}"]) for name in ("mean", "std")]
    state_stats = [torch.from_numpy(stats[f"{converter.STATE}.{name}"]) for name in ("mean", "std")]
    torch.testing.assert_close(seen["observation.images"][0], (image - image_stats[0]) / (image_stats[1] + eps))
    torch.testing.assert_close(seen[converter.STATE], (state - state_stats[0]) / (state_stats[1] + eps))
    expected = torch.from_numpy(stats["action.std"]) + torch.from_numpy(stats["action.mean"])
    torch.testing.assert_close(actions, expected.expand(1, 100, 14))


def test_conversion_exports_the_policy_interface(converted: Path, load_script):
    assert converted.name == "model.onnx"

    load_script("convert").validate_export(converted)
