"""Checks of the conversion's source pin, the interface of the graphs it publishes, and its comparisons."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model as load_metadata

ROOT = Path(__file__).resolve().parents[4]
MODEL_DIR = ROOT / "models/mask2former_swin_t_coco"
OPSET = onnx_opset_version()
# A component with two inputs and one with two outputs.
COMPONENT = "transformer_decoder"


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


@pytest.fixture
def surgery(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("surgery")


def test_source_must_be_the_pinned_file_set(converter: ModuleType) -> None:
    converter.validate_source(load_metadata(MODEL_DIR)["conversion"]["default"]["source"])
    with pytest.raises(ValueError, match="config.json, model.safetensors"):
        converter.validate_source(
            {
                "type": "file_set",
                "entrypoint": "config.json",
                "files": [{"path": "config.json"}, {"path": "pytorch_model.bin"}],
            }
        )


def test_declared_outputs_are_one_graph_per_component_in_compile_order(surgery: ModuleType) -> None:
    declared = conversion_outputs(MODEL_DIR)

    assert declared == [f"{component}.onnx" for component in surgery.COMPONENTS]


def test_every_component_input_is_an_earlier_output_of_the_same_shape(surgery: ModuleType) -> None:
    available = dict(surgery.INTERFACES[surgery.COMPONENTS[0]]["inputs"])

    for component in surgery.COMPONENTS:
        interface = surgery.INTERFACES[component]
        assert {name: available.get(name) for name in interface["inputs"]} == interface["inputs"], component
        available.update(interface["outputs"])


def _component_graph(surgery: ModuleType, case: str) -> onnx.ModelProto:
    """A graph with COMPONENT's interface whose outputs are constants, with one property broken."""
    helper = onnx.helper
    interface = surgery.INTERFACES[COMPONENT]
    inputs, outputs = (
        [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in interface[kind].items()]
        for kind in ("inputs", "outputs")
    )
    if case == "dtype":
        inputs[0].type.tensor_type.elem_type = onnx.TensorProto.DOUBLE
    elif case == "shape":
        inputs[0].type.tensor_type.shape.dim[3].dim_value += 1
    elif case == "missing":
        outputs.pop()
    elif case == "order":
        inputs.reverse()
    nodes = []
    for value in outputs:
        shape = [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        tensor = helper.make_tensor(value.name, onnx.TensorProto.FLOAT, shape, np.zeros(int(np.prod(shape))))
        nodes.append(helper.make_node("Constant", [], [value.name], value=tensor))
    graph = helper.make_graph(nodes, "fixture", inputs, outputs)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET - 1 if case == "opset" else OPSET)])


@pytest.mark.parametrize("case", ["valid", "opset", "dtype", "shape", "missing", "order"])
def test_an_exported_graph_must_have_its_components_interface(tmp_path: Path, surgery: ModuleType, case: str) -> None:
    path = tmp_path / f"{COMPONENT}.onnx"
    onnx.save(_component_graph(surgery, case), path)

    if case == "valid":
        surgery.validate_export(path, COMPONENT)
    else:
        with pytest.raises(ValueError):
            surgery.validate_export(path, COMPONENT)


def _shapes(values) -> list[tuple[str, list[int]]]:
    return [(value.name, [dim.dim_value for dim in value.type.tensor_type.shape.dim]) for value in values]


def test_converted_graphs_have_surgery_interfaces(converted: Path, surgery: ModuleType) -> None:
    names = conversion_outputs(MODEL_DIR)
    assert converted.name == names[0]

    graphs = {component: onnx.load(converted.with_name(name)) for component, name in zip(surgery.COMPONENTS, names)}

    for component, graph in graphs.items():
        onnx.checker.check_model(graph, full_check=True)
        assert {opset.domain: opset.version for opset in graph.opset_import} == {"": OPSET}
        interface = surgery.INTERFACES[component]
        assert _shapes(graph.graph.input) == list(interface["inputs"].items())
        assert _shapes(graph.graph.output) == list(interface["outputs"].items())


@pytest.mark.parametrize("case", ["valid", "shape", "nan", "drift"])
def test_features_must_equal_transformers_within_tolerance(converter: ModuleType, case: str) -> None:
    expected = np.random.RandomState(0).normal(0, 4, (1, 96, 8, 8)).astype(np.float32)
    actual = expected + 1e-5
    if case == "shape":
        actual = actual[:, :80]
    elif case == "nan":
        actual[0, 0, 0, 0] = np.nan
    elif case == "drift":
        actual = expected + 0.01

    if case == "valid":
        assert converter.largest_difference(expected, actual, "features") == pytest.approx(1e-5, rel=0.1)
    else:
        with pytest.raises(AssertionError, match="features"):
            converter.largest_difference(expected, actual, "features")


@pytest.mark.parametrize("case", ["valid", "flipped_queries", "sign_flips", "drift", "shape", "nan"])
def test_mask_logits_tolerate_only_rare_mask_flips(converter: ModuleType, case: str) -> None:
    expected = np.random.RandomState(0).normal(0, 8, (1, 100, 96, 96)).astype(np.float32)
    actual = expected + 1e-5
    match = "agreement"
    if case == "flipped_queries":
        # Mask decisions at float ties moved a few queries' logits, away from 0.
        actual[0, :8] += 0.2 * np.sign(actual[0, :8])
    elif case == "sign_flips":
        actual[0, :20] = -actual[0, :20]
    elif case == "drift":
        actual = expected * 1.01
    elif case == "shape":
        actual, match = actual[:, :99], "unexpected or non-finite"
    elif case == "nan":
        actual[0, 0, 0, 0], match = np.nan, "unexpected or non-finite"

    def agreement() -> float:
        return converter.decision_agreement(
            expected, actual, lambda value: value > 0, converter.MASK_AGREEMENT, "masks"
        )

    if case in ("valid", "flipped_queries"):
        assert agreement() >= converter.MASK_AGREEMENT
    else:
        with pytest.raises(ValueError, match=match):
            agreement()


@pytest.mark.parametrize("case", ["valid", "one_query", "wrong_classes"])
def test_class_logits_must_pick_the_same_classes(converter: ModuleType, case: str) -> None:
    expected = np.random.RandomState(0).normal(0, 4, (1, 100, 81)).astype(np.float32)
    actual = expected + 1e-5
    if case == "one_query":
        actual[0, 3] = actual[0, 3, ::-1]
    elif case == "wrong_classes":
        actual = actual[:, :, ::-1].copy()

    def agreement() -> float:
        return converter.decision_agreement(
            expected, actual, lambda value: value.argmax(-1), converter.CLASS_AGREEMENT, "classes"
        )

    if case in ("valid", "one_query"):
        assert agreement() >= converter.CLASS_AGREEMENT
    else:
        with pytest.raises(ValueError, match="agreement"):
            agreement()


def test_tiled_sampling_equals_one_grid_sample(surgery: ModuleType) -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(0)
    size = 2 * surgery.TILE - 2
    value = torch.randn(1, 8, size, size, generator=generator)
    # Points over the map and a little beyond it, and points on the tiles' shared pixels.
    x = torch.rand(1, 500, 4, 1, generator=generator) * 2.1 - 1.05
    y = torch.rand(1, 500, 4, 1, generator=generator) * 2.1 - 1.05
    shared = torch.tensor([size - surgery.TILE - 0.1, size - surgery.TILE, surgery.TILE - 1.5, surgery.TILE - 1.0])
    x[0, :8, :, 0] = (shared[None] * 2 + 1) / size - 1

    tiled = surgery.sample_bilinear(value, x, y)

    whole = torch.nn.functional.grid_sample(value, torch.cat([x, y], 3), mode="bilinear", align_corners=False)
    assert tiled.shape == whole.shape
    torch.testing.assert_close(tiled, whole, rtol=1e-5, atol=1e-5)
