"""Checks of the conversion's source pin, the checkpoint's parameter names, the rewrite and the graphs it publishes."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnx
import pytest
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_and_validate_model


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


@pytest.fixture
def surgery(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("surgery")


def _checkpoint_names(surgery: ModuleType) -> list[str]:
    """Every parameter name of the pinned checkpoint, in its own naming."""
    names = ["vfe.pfn_layers.0.mlp.lins.0.weight"]
    batch_norm = ("weight", "bias", "running_mean", "running_var", "num_batches_tracked")
    names += [f"vfe.pfn_layers.0.mlp.norms.0.module.{name}" for name in batch_norm]
    for block, layers in enumerate(surgery.BACKBONE_LAYERS):
        for layer in range(1, layers + 2):
            names += [f"backbone.blocks.{block}.{layer}.conv.weight"]
            names += [f"backbone.blocks.{block}.{layer}.norm.{name}" for name in batch_norm]
        names += [f"backbone.deblocks.{block}.conv.weight"]
        names += [f"backbone.deblocks.{block}.norm.{name}" for name in batch_norm]
    for head in ("conv_cls", "conv_box", "conv_dir_cls"):
        names += [f"head.{head}.weight", f"head.{head}.bias"]
    return names


def _member(path: str) -> dict[str, str]:
    return {"path": path, "uri": f"https://raw.githubusercontent.com/open-mmlab/OpenPCDet/rev/{path}"}


@pytest.mark.parametrize("case", ["declared", "without_code", "single_file"])
def test_source_must_be_the_checkpoint_and_openpcdet_code(converter: ModuleType, model_dir: Path, case: str) -> None:
    source = load_and_validate_model(model_dir)["conversion"]["default"]["source"]
    if case == "without_code":
        source = {"type": "file_set", "entrypoint": converter.CHECKPOINT, "files": [_member(converter.CHECKPOINT)]}
    elif case == "single_file":
        source = {"type": "file", "uri": "https://drive.google.com/pointpillar_7728.pth"}

    if case == "declared":
        converter.validate_source(source)
        return
    with pytest.raises(ValueError, match="Expected the file set"):
        converter.validate_source(source)


# OpenPCDet's three pinned files, reduced to the layers and forward passes the conversion runs, so the tests download
# nothing. pillar_vfe.py keeps its relative import of vfe_template.py.
VFE_TEMPLATE = """
import torch.nn as nn


class VFETemplate(nn.Module):
    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
"""
PILLAR_VFE = """
import torch
import torch.nn as nn
import torch.nn.functional as F

from .vfe_template import VFETemplate


class PFNLayer(nn.Module):
    def __init__(self, in_channels, out_channels, use_norm=True, last_layer=False):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels, bias=False)
        self.norm = nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01)

    def forward(self, inputs):
        x = self.norm(self.linear(inputs).permute(0, 2, 1)).permute(0, 2, 1)
        return torch.max(F.relu(x), dim=1, keepdim=True)[0]


class PillarVFE(VFETemplate):
    def __init__(self, model_cfg, num_point_features, voxel_size, point_cloud_range, **kwargs):
        super().__init__(model_cfg=model_cfg)
        num_filters = [num_point_features + 6, *self.model_cfg.NUM_FILTERS]
        self.pfn_layers = nn.ModuleList([PFNLayer(num_filters[0], num_filters[1], self.model_cfg.USE_NORM, True)])
        self.voxel_x, self.voxel_y, self.voxel_z = voxel_size
        self.x_offset = self.voxel_x / 2 + point_cloud_range[0]
        self.y_offset = self.voxel_y / 2 + point_cloud_range[1]
        self.z_offset = self.voxel_z / 2 + point_cloud_range[2]

    def forward(self, batch_dict, **kwargs):
        voxels, counts, coords = batch_dict['voxels'], batch_dict['voxel_num_points'], batch_dict['voxel_coords']
        mean = voxels[:, :, :3].sum(dim=1, keepdim=True) / counts.type_as(voxels).view(-1, 1, 1)
        cells = coords.to(voxels.dtype).unsqueeze(1)
        f_center = torch.zeros_like(voxels[:, :, :3])
        f_center[:, :, 0] = voxels[:, :, 0] - (cells[:, :, 3] * self.voxel_x + self.x_offset)
        f_center[:, :, 1] = voxels[:, :, 1] - (cells[:, :, 2] * self.voxel_y + self.y_offset)
        f_center[:, :, 2] = voxels[:, :, 2] - (cells[:, :, 1] * self.voxel_z + self.z_offset)
        features = torch.cat([voxels, voxels[:, :, :3] - mean, f_center], dim=-1)
        mask = counts.unsqueeze(1).int() > torch.arange(features.shape[1], dtype=torch.int).view(1, -1)
        features *= mask.unsqueeze(-1).type_as(voxels)
        for pfn in self.pfn_layers:
            features = pfn(features)
        batch_dict['pillar_features'] = features.squeeze()
        return batch_dict
"""
BASE_BEV_BACKBONE = """
import torch
import torch.nn as nn


class BaseBEVBackbone(nn.Module):
    def __init__(self, model_cfg, input_channels):
        super().__init__()
        cfg = model_cfg
        c_in_list = [input_channels, *cfg.NUM_FILTERS[:-1]]
        self.blocks, self.deblocks = nn.ModuleList(), nn.ModuleList()
        for idx, filters in enumerate(cfg.NUM_FILTERS):
            layers = [
                nn.ZeroPad2d(1),
                nn.Conv2d(c_in_list[idx], filters, 3, stride=cfg.LAYER_STRIDES[idx], padding=0, bias=False),
                nn.BatchNorm2d(filters, eps=1e-3, momentum=0.01), nn.ReLU(),
            ]
            for _ in range(cfg.LAYER_NUMS[idx]):
                layers += [nn.Conv2d(filters, filters, 3, padding=1, bias=False),
                           nn.BatchNorm2d(filters, eps=1e-3, momentum=0.01), nn.ReLU()]
            self.blocks.append(nn.Sequential(*layers))
            stride, up = cfg.UPSAMPLE_STRIDES[idx], cfg.NUM_UPSAMPLE_FILTERS[idx]
            self.deblocks.append(nn.Sequential(nn.ConvTranspose2d(filters, up, stride, stride=stride, bias=False),
                                               nn.BatchNorm2d(up, eps=1e-3, momentum=0.01), nn.ReLU()))

    def forward(self, data_dict):
        x, ups = data_dict['spatial_features'], []
        for block, deblock in zip(self.blocks, self.deblocks):
            x = block(x)
            ups.append(deblock(x))
        data_dict['spatial_features_2d'] = torch.cat(ups, dim=1)
        return data_dict
"""
STAND_INS = {"vfe_template.py": VFE_TEMPLATE, "pillar_vfe.py": PILLAR_VFE, "base_bev_backbone.py": BASE_BEV_BACKBONE}


def _stand_in(tmp_path: Path, surgery: ModuleType):
    """OpenPCDet's PointPillars layers from the stand-in files, with random batch norm statistics."""
    torch = pytest.importorskip("torch")
    for name, code in STAND_INS.items():
        (tmp_path / name).write_text(code, encoding="utf-8")
    torch.manual_seed(0)
    pointpillars = surgery.openpcdet_pointpillars(surgery.load_upstream(tmp_path))
    for layer in pointpillars.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            layer.running_mean.uniform_(-0.5, 0.5)
            layer.running_var.uniform_(0.5, 2.0)
            layer.weight.data.uniform_(0.5, 1.5)
            layer.bias.data.uniform_(-0.5, 0.5)
    return pointpillars.eval()


def test_load_upstream_needs_every_pinned_file(tmp_path: Path, surgery: ModuleType) -> None:
    (tmp_path / "pillar_vfe.py").write_text(PILLAR_VFE, encoding="utf-8")

    with pytest.raises(ValueError, match="vfe_template.py, base_bev_backbone.py"):
        surgery.load_upstream(tmp_path)


@pytest.mark.parametrize(
    ("checkpoint_name", "openpcdet_name"),
    [
        ("vfe.pfn_layers.0.mlp.lins.0.weight", "vfe.pfn_layers.0.linear.weight"),
        ("vfe.pfn_layers.0.mlp.norms.0.module.running_var", "vfe.pfn_layers.0.norm.running_var"),
        ("backbone.blocks.0.1.conv.weight", "backbone_2d.blocks.0.1.weight"),
        ("backbone.blocks.0.4.norm.bias", "backbone_2d.blocks.0.11.bias"),
        ("backbone.blocks.2.6.conv.weight", "backbone_2d.blocks.2.16.weight"),
        ("backbone.deblocks.1.conv.weight", "backbone_2d.deblocks.1.0.weight"),
        ("backbone.deblocks.2.norm.running_mean", "backbone_2d.deblocks.2.1.running_mean"),
        ("head.conv_dir_cls.bias", "dense_head.conv_dir_cls.bias"),
    ],
)
def test_checkpoint_names_map_to_openpcdet_names(surgery: ModuleType, checkpoint_name: str, openpcdet_name: str):
    mapped = surgery.openpcdet_name(checkpoint_name)

    assert mapped == openpcdet_name


def test_an_unknown_checkpoint_name_is_rejected(surgery: ModuleType) -> None:
    with pytest.raises(ValueError, match="no OpenPCDet name"):
        surgery.openpcdet_name("global_step")


def test_the_checkpoint_names_fill_every_openpcdet_parameter(tmp_path: Path, surgery: ModuleType) -> None:
    expected = set(_stand_in(tmp_path, surgery).state_dict())

    assert {surgery.openpcdet_name(name) for name in _checkpoint_names(surgery)} == expected


def test_the_pillar_feature_network_on_decorated_points_computes_pillar_vfe(tmp_path: Path, surgery: ModuleType):
    torch = pytest.importorskip("torch")
    pointpillars = _stand_in(tmp_path, surgery)
    points, counts, rows, cols = surgery.synthetic_voxels(1)

    with torch.inference_mode():
        pillars = torch.from_numpy(surgery.decorate(points, counts, rows, cols))
        rewritten = surgery.mla_graphs(pointpillars)["pfn"](pillars).numpy()
        expected = pointpillars.vfe(surgery.openpcdet_voxels(points, counts, rows, cols))["pillar_features"].numpy()

    assert list(rewritten.shape) == surgery.OUTPUTS["pfn"]["pillar_features"]
    np.testing.assert_allclose(rewritten[0, :, : surgery.SYNTHETIC_PILLARS, 0].T, expected, rtol=1e-4, atol=1e-4)


def test_the_backbone_graph_returns_the_heads_channels_first(tmp_path: Path, surgery: ModuleType) -> None:
    torch = pytest.importorskip("torch")
    pointpillars = _stand_in(tmp_path, surgery)
    canvas = torch.zeros(1, surgery.PILLAR_FEATURES, 64, 64)
    canvas[0, :, 10:20, 30:40] = 1.0

    with torch.inference_mode():
        heads = surgery.mla_graphs(pointpillars)["backbone"](canvas)
        features = pointpillars.backbone_2d({"spatial_features": canvas})["spatial_features_2d"]
        head = pointpillars.dense_head
        expected = [conv(features) for conv in (head.conv_cls, head.conv_box, head.conv_dir_cls)]

    assert [head.shape[1] for head in heads] == [shape[1] for shape in surgery.OUTPUTS["backbone"].values()]
    assert [list(head.shape[2:]) for head in heads] == [[32, 32]] * 3
    for actual, wanted in zip(heads, expected, strict=True):
        np.testing.assert_allclose(actual.numpy(), wanted.numpy())


@pytest.mark.parametrize("case", ["valid", "changed_weight"])
def test_upstream_parity_compares_the_export_with_openpcdet(
    tmp_path: Path, surgery: ModuleType, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    pytest.importorskip("onnxsim")
    pytest.importorskip("onnxruntime")
    (tmp_path / "upstream").mkdir()
    pointpillars = _stand_in(tmp_path / "upstream", surgery)
    # A smaller backbone canvas keeps the test fast; the comparison does not depend on the grid size.
    monkeypatch.setitem(surgery.INPUTS["backbone"], "bev", [1, surgery.PILLAR_FEATURES, 64, 64])
    for name in surgery.OUTPUTS["backbone"]:
        monkeypatch.setitem(surgery.OUTPUTS["backbone"], name, [*surgery.OUTPUTS["backbone"][name][:2], 32, 32])
    monkeypatch.setattr(surgery, "GRID_ROWS", 64)
    monkeypatch.setattr(surgery, "GRID_COLS", 64)
    monkeypatch.setattr(surgery, "SYNTHETIC_PILLARS", 500)
    graphs = surgery.mla_graphs(pointpillars)
    paths = []
    for component_id in surgery.COMPONENT_IDS:
        paths.append(tmp_path / surgery.GRAPHS[component_id])
        surgery._export(graphs[component_id], component_id, paths[-1])


    if case == "valid":
        assert max(surgery.upstream_parity_errors(pointpillars, paths).values()) < surgery.PFN_TOLERANCE
        return
    model = onnx.load(paths[0])
    weight = model.graph.initializer[0]
    values = onnx.numpy_helper.to_array(weight) * 1.1
    weight.CopyFrom(onnx.numpy_helper.from_array(values, weight.name))
    onnx.save(model, paths[0])
    with pytest.raises(AssertionError):
        surgery.upstream_parity_errors(pointpillars, paths)


def test_synthetic_pillars_are_decorated_like_the_voxelizer(surgery: ModuleType) -> None:
    pillars = surgery.synthetic_pillars(1)[0].transpose(1, 2, 0)  # [pillars, points, 10]

    used = pillars.any(axis=-1)
    counts = used.sum(axis=1)
    assert list(pillars.shape) == [surgery.MAX_PILLARS, surgery.POINTS_PER_PILLAR, surgery.POINT_FEATURES]
    assert (counts[: surgery.SYNTHETIC_PILLARS] >= 1).all() and not used[surgery.SYNTHETIC_PILLARS :].any()
    # The used slots come first, and the offsets from the points' mean sum to zero over a pillar.
    assert (used == (np.arange(surgery.POINTS_PER_PILLAR)[None, :] < counts[:, None])).all()
    np.testing.assert_allclose(pillars[:, :, 4:7].sum(axis=1), 0, atol=1e-4)
    # Every point lies within its pillar: at most half a pillar from its centre in x and y.
    assert np.abs(pillars[:, :, 7:9]).max() <= surgery.VOXEL_SIZE[0] / 2 + 1e-6


def test_synthetic_canvas_is_sparse_and_non_negative(surgery: ModuleType) -> None:
    canvas = surgery.synthetic_canvas(1)

    assert list(canvas.shape) == surgery.INPUTS["backbone"]["bev"]
    assert canvas.min() >= 0
    assert canvas.any(axis=1).sum() <= surgery.SYNTHETIC_PILLARS


def _graph(interface: dict[str, list[int]], inputs: int, opset: int, elem_type: int) -> onnx.ModelProto:
    helper = onnx.helper
    values = [helper.make_tensor_value_info(name, elem_type, shape) for name, shape in interface.items()]
    nodes = [helper.make_node("Constant", [], [value.name], value=helper.make_tensor(
        value.name, elem_type, [], [0.0])) for value in values[inputs:]]
    graph = helper.make_graph(nodes, "fixture", values[:inputs], values[inputs:])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("valid", None),
        ("order", "expected inputs and outputs"),
        ("shape", "bev must be float32"),
        ("dtype", "bev must be float32"),
        ("opset", "The export requires opset"),
        ("external", "every weight must be inside the file"),
    ],
)
def test_validate_export_requires_the_component_interface(
    tmp_path: Path, surgery: ModuleType, case: str, message: str | None
) -> None:
    interface = {**surgery.INPUTS["backbone"], **surgery.OUTPUTS["backbone"]}
    opset, elem_type = onnx_opset_version(), onnx.TensorProto.FLOAT
    if case == "order":
        interface = dict(reversed(list(interface.items())))
    elif case == "shape":
        interface["bev"] = [1, 64, 248, 216]
    elif case == "dtype":
        elem_type = onnx.TensorProto.DOUBLE
    elif case == "opset":
        opset -= 1
    path = tmp_path / "backbone.onnx"
    model = _graph(interface, 1, opset, elem_type)
    if case == "external":
        weight = onnx.numpy_helper.from_array(np.zeros(1024, dtype=np.float32), "weight")
        model.graph.initializer.append(weight)
        onnx.save(model, path, save_as_external_data=True, location="weights.bin", size_threshold=0)
    else:
        onnx.save(model, path)

    if case == "valid":
        surgery.validate_export(path, "backbone")
        return
    with pytest.raises(ValueError, match=message):
        surgery.validate_export(path, "backbone")


def test_converted_graphs_are_the_two_components_surgery_exports(
    converted: Path, model_dir: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    graphs = [converted.parent / name for name in conversion_outputs(model_dir)]

    assert graphs[0] == converted
    for component_id, graph in zip(surgery.COMPONENT_IDS, graphs, strict=True):
        model = onnx.load(graph)
        onnx.checker.check_model(model, full_check=True)
        assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", onnx_opset_version())]
        # validate_export also requires float32 values in the interface's order and every weight inside the file.
        surgery.validate_export(graph, component_id)
        assert {node.op_type for node in model.graph.node} <= {"Conv", "ConvTranspose", "Relu", "MaxPool", "Concat"}
