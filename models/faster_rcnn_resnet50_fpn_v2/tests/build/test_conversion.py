"""Host checks of the graph surgery on a small export that has the detector's tensor names and layouts."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
from model_utils.onnx_graph import shapes
from onnx import TensorProto, helper, numpy_helper


class Export:
    """Collects a graph's nodes and seeded weights."""

    def __init__(self) -> None:
        self.rng = np.random.default_rng(0)
        self.nodes: list[onnx.NodeProto] = []
        self.weights: list[onnx.TensorProto] = []

    def weight(self, name: str, *shape: int) -> str:
        # Weights this small keep every value near the size of its input.
        values = self.rng.standard_normal(shape).astype(np.float32) / np.sqrt(np.prod(shape[1:], dtype=np.float32))
        self.weights.append(numpy_helper.from_array(values, name))
        return name

    def layer(self, operator: str, source: str, output: str, weight: str, **attributes: object) -> str:
        self.nodes.append(
            helper.make_node(operator, [source, weight, f"{weight}_bias"], [output], output, **attributes)
        )
        return output

    def relu(self, source: str) -> str:
        self.nodes.append(helper.make_node("Relu", [source], [f"{source}_relu"], f"{source}_relu"))
        return f"{source}_relu"


def export_backbone(export: Export, surgery: ModuleType) -> None:
    """One convolution per FPN level, and a proposal head whose two convolutions run on all five levels."""
    export.nodes.append(helper.make_node("Identity", ["images"], [surgery.SOURCE_IMAGE], "transform"))
    for name, channels in (("cls_logits", surgery.ANCHORS), ("bbox_pred", 4 * surgery.ANCHORS)):
        export.weight(name, channels, surgery.CHANNELS, 1, 1)
        export.weight(f"{name}_bias", channels)

    for level, stride in enumerate(surgery.STRIDES):
        if level < len(surgery.SOURCE_FEATURES):
            weight = export.weight(f"fpn{level}", surgery.CHANNELS, 3, 1, 1)
            export.weight(f"{weight}_bias", surgery.CHANNELS)
            features = export.layer(
                "Conv", surgery.SOURCE_IMAGE, surgery.SOURCE_FEATURES[level], weight, strides=[stride, stride]
            )
        else:
            pool = helper.make_node("MaxPool", [features], ["p6"], "p6", kernel_shape=[1, 1], strides=[2, 2])
            export.nodes.append(pool)
            features = "p6"
        export.layer("Conv", features, surgery.SOURCE_OBJECTNESS[level], "cls_logits")
        export.layer("Conv", features, surgery.SOURCE_DELTAS[level], "bbox_pred")


def export_pooling(export: Export, surgery: ModuleType, regions: int) -> None:
    """RoIAlign of fixed boxes, a quarter of them on each level."""
    corners = export.rng.uniform(0, 600, (regions, 2)).astype(np.float32)
    boxes = np.concatenate([corners, corners + 150], axis=1)
    for level, members in enumerate(np.array_split(boxes, 4)):
        export.weights.append(numpy_helper.from_array(members, f"boxes{level}"))
        export.weights.append(numpy_helper.from_array(np.zeros(len(members), np.int64), f"batch{level}"))
        inputs = [surgery.SOURCE_FEATURES[level], f"boxes{level}", f"batch{level}"]
        scale = 1 / surgery.STRIDES[level]
        export.nodes.append(
            helper.make_node(
                "RoiAlign", inputs, [f"pooled{level}"], output_height=7, output_width=7, spatial_scale=scale
            )
        )
    pooled = [f"pooled{level}" for level in range(4)]
    export.nodes.append(helper.make_node("Concat", pooled, [surgery.SOURCE_REGIONS], "box_roi_pool", axis=0))


def export_box_head(export: Export, surgery: ModuleType) -> None:
    """The detector's per-region network: four convolutions, a dense layer and the two predictors."""
    tensor = surgery.SOURCE_REGIONS
    for index in range(4):
        weight = export.weight(f"box_conv{index}", surgery.CHANNELS, surgery.CHANNELS, 3, 3)
        export.weight(f"{weight}_bias", surgery.CHANNELS)
        tensor = export.relu(export.layer("Conv", tensor, f"box{index}", weight, pads=[1, 1, 1, 1]))

    def dense(source: str, output: str, rows: int, columns: int) -> str:
        weight = export.weight(f"{output}_weight", rows, columns)
        export.weight(f"{weight}_bias", rows)
        return export.layer("Gemm", source, output, weight, transB=1)

    export.nodes.append(helper.make_node("Flatten", [tensor], ["flat"], "flat"))
    hidden = export.relu(dense("flat", "hidden", 32, surgery.CHANNELS * surgery.POOL**2))
    export.nodes.append(helper.make_node("Flatten", [hidden], ["hidden_flat"], "hidden_flat"))
    for output, columns in zip(surgery.SOURCE_BOX_HEAD_OUTPUTS, (surgery.CLASSES, 4 * surgery.CLASSES), strict=True):
        dense("hidden_flat", output, columns, 32)


@pytest.fixture
def surgery(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("surgery")


@pytest.fixture(params=[310])
def export(surgery: ModuleType, request: pytest.FixtureRequest) -> onnx.ModelProto:
    export = Export()
    export_backbone(export, surgery)
    # A map of the same shape as P2, for a cut at the wrong tensor.
    export.relu(surgery.SOURCE_FEATURES[0])
    export_pooling(export, surgery, request.param)
    export_box_head(export, surgery)
    graph = helper.make_graph(
        export.nodes,
        "export",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 224, 224])],
        [],
        export.weights,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=8)


@pytest.fixture
def source(export: onnx.ModelProto, tmp_path: Path) -> Path:
    path = tmp_path / "export.onnx"
    onnx.save(export, path)
    return path


def expected_interfaces(surgery: ModuleType) -> dict[str, dict[str, list[int]]]:
    return {
        "backbone.onnx": {surgery.IMAGE: [1, 3, 800, 1344], surgery.BACKBONE_OUTPUT: [1, 271, 1, 89523]},
        "box_head.onnx": {
            surgery.REGION_GRID: [1, 256, 200, 96],
            "class_logits": [1, 91, 25, 12],
            "box_regression": [1, 364, 25, 12],
        },
    }


# The source can propose more regions than the box head takes, or fewer.
@pytest.mark.parametrize("export", [310, 40], indirect=True)
def test_conversion_publishes_both_networks_after_comparing_them_with_the_source(
    load_script: Callable[[str], ModuleType], surgery: ModuleType, source: Path, tmp_path: Path, model_dir: Path
) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxsim")

    graphs = load_script("convert").convert(source, tmp_path / "converted")

    assert [graph.name for graph in graphs] == list(conversion_outputs(model_dir))
    for graph in graphs:
        model = onnx.load(graph)
        assert shapes([*model.graph.input, *model.graph.output]) == expected_interfaces(surgery)[graph.name]


def test_conversion_publishes_nothing_when_a_region_reads_its_neighbour(
    load_script: Callable[[str], ModuleType],
    surgery: ModuleType,
    source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxsim")
    monkeypatch.setattr(surgery, "gap_mask", lambda: np.ones((1, 1, *surgery.GRID_SHAPE[2:]), np.float32))

    with pytest.raises(AssertionError):
        load_script("convert").convert(source, tmp_path / "converted")

    assert not (tmp_path / "converted").exists()


def test_conversion_publishes_nothing_when_a_cut_names_the_wrong_tensor(
    load_script: Callable[[str], ModuleType],
    surgery: ModuleType,
    source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxsim")
    features = surgery.SOURCE_FEATURES
    monkeypatch.setattr(surgery, "SOURCE_FEATURES", (f"{features[0]}_relu", *features[1:]))

    with pytest.raises(AssertionError):
        load_script("convert").convert(source, tmp_path / "converted")

    assert not (tmp_path / "converted").exists()


def test_surgery_rejects_an_export_without_the_cut_tensors(surgery: ModuleType, export: onnx.ModelProto) -> None:
    export.graph.node[0].output[0] = "renamed"

    with pytest.raises(ValueError, match="has no tensors"):
        surgery.cut_backbone(export)


def test_gains_are_not_folded_into_weights_that_another_layer_reads(
    surgery: ModuleType, export: onnx.ModelProto
) -> None:
    backbone = surgery.cut_backbone(export)
    source = surgery.SOURCE_FEATURES[0]
    backbone.graph.node.append(helper.make_node("Conv", [source, "cls_logits", "cls_logits_bias"], ["other"], "other"))

    with pytest.raises(ValueError, match="Expected only"):
        surgery.divide_proposal_outputs(backbone)


def test_the_box_head_rewrite_rejects_another_network(surgery: ModuleType, export: onnx.ModelProto) -> None:
    box_head = surgery.cut_box_head(export, surgery.REGIONS)
    del box_head.graph.node[1]

    with pytest.raises(ValueError, match="Unexpected box head operators"):
        surgery.tile_box_head(box_head)


def test_only_the_pinned_export_converts(
    load_script: Callable[[str], ModuleType], declared_source: dict[str, object]
) -> None:
    convert = load_script("convert")

    convert.validate_source(declared_source)
    with pytest.raises(ValueError, match="Expected the ONNX Model Zoo file"):
        convert.validate_source({**declared_source, "uri": "hf://models/other/model.onnx"})


def test_converted_graphs_have_the_declared_interfaces(converted: Path, surgery: ModuleType) -> None:
    for name, interface in expected_interfaces(surgery).items():
        model = onnx.load(converted.parent / name)
        assert shapes([*model.graph.input, *model.graph.output]) == interface
        assert {node.op_type for node in model.graph.node} <= {
            "Add",
            "Concat",
            "Conv",
            "MaxPool",
            "Mul",
            "Relu",
            "Reshape",
            "Resize",
        }
