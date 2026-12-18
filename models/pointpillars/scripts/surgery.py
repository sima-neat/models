"""Rebuild PointPillars' pillar feature network and its backbone with the anchor head for the MLA, export each, and
check both graphs against OpenPCDet's own code.

PointPillars runs as two graphs, because the steps around them are not neural network layers: the application
groups the points into pillars and decorates each point before the pillar feature network, scatters the pillar
features onto the bird's-eye-view grid between the two graphs, and decodes the anchors and removes overlapping boxes
after the backbone. Each graph keeps OpenPCDet's computation:

- pfn.onnx is OpenPCDet's PFNLayer: the linear layer, the batch norm, the ReLU and the maximum over a pillar's
  points, written as a 1x1 convolution and a max pool over a [1, 10, pillars, points] tensor.
- backbone.onnx is OpenPCDet's BaseBEVBackbone and the three convolutions of AnchorHeadSingle, before the head
  permutes them to channels-last. On the MLA every tensor is channels-last already.

The conversion's file set pins OpenPCDet's pillar_vfe.py, vfe_template.py and base_bev_backbone.py beside the
checkpoint, and load_pointpillars builds PillarVFE and BaseBEVBackbone from them. AnchorHeadSingle is not imported,
because its template pulls in OpenPCDet's training code; its three 1x1 convolutions are built here.

convert.py calls prepare_model on the fetched checkpoint, then upstream_parity_errors, which compares each graph with
OpenPCDet's PillarVFE, from the raw points it decorates itself, and with BaseBEVBackbone and the head on seeded
synthetic inputs. compile.py imports the interface and the synthetic inputs from here.
"""

from __future__ import annotations

import importlib
import re
import sys
import types
from pathlib import Path

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version

# OpenPCDet's tools/cfgs/kitti_models/pointpillar.yaml at commit 233f849829b6ac19afb8af8837a0246890908755.
POINT_CLOUD_RANGE = (0.0, -39.68, -3.0, 69.12, 39.68, 1.0)  # x, y, z minimum, then maximum, in metres
VOXEL_SIZE = (0.16, 0.16, 4.0)
GRID_ROWS, GRID_COLS = 496, 432  # y cells, x cells
POINTS_PER_PILLAR = 32
# The pillar feature network takes this many pillars a frame, and the application drops any beyond it. KITTI scans
# cropped to the front camera's view hold 3,000 to 9,000 pillars; OpenPCDet's own test-time cap is 40,000.
MAX_PILLARS = 12000
# x, y, z and intensity, then the offsets from the mean of the pillar's points and from the pillar's centre.
POINT_FEATURES = 10
PILLAR_FEATURES = 64
BACKBONE_LAYERS = (3, 5, 5)
BACKBONE_STRIDES = (2, 2, 2)
BACKBONE_FILTERS = (64, 128, 256)
UPSAMPLE_STRIDES = (1, 2, 4)
UPSAMPLE_FILTERS = (128, 128, 128)
BATCH_NORM_EPS = 1e-3
HEAD_ROWS, HEAD_COLS = GRID_ROWS // 2, GRID_COLS // 2
CLASSES = ("Car", "Pedestrian", "Cyclist")
ANCHORS_PER_CELL = len(CLASSES) * 2  # each class at yaw 0 and at yaw pi/2
BOX_CODE_SIZE = 7
DIRECTION_BINS = 2

COMPONENT_IDS = ("pfn", "backbone")
INPUTS = {
    "pfn": {"pillars": [1, POINT_FEATURES, MAX_PILLARS, POINTS_PER_PILLAR]},
    "backbone": {"bev": [1, PILLAR_FEATURES, GRID_ROWS, GRID_COLS]},
}
OUTPUTS = {
    "pfn": {"pillar_features": [1, PILLAR_FEATURES, MAX_PILLARS, 1]},
    "backbone": {
        "cls": [1, ANCHORS_PER_CELL * len(CLASSES), HEAD_ROWS, HEAD_COLS],
        "box": [1, ANCHORS_PER_CELL * BOX_CODE_SIZE, HEAD_ROWS, HEAD_COLS],
        "dir": [1, ANCHORS_PER_CELL * DIRECTION_BINS, HEAD_ROWS, HEAD_COLS],
    },
}
GRAPHS = {"pfn": "pfn.onnx", "backbone": "backbone.onnx"}

# OpenPCDet's files the conversion's file set pins beside the checkpoint, imported as one package because
# pillar_vfe.py imports vfe_template.py relative to itself.
UPSTREAM_PACKAGE = "openpcdet_233f849"
UPSTREAM_CODE = ("pillar_vfe.py", "vfe_template.py", "base_bev_backbone.py")
# The MODEL sections of pointpillar.yaml that PillarVFE and BaseBEVBackbone read.
VFE_CONFIG = {"USE_NORM": True, "WITH_DISTANCE": False, "USE_ABSLOTE_XYZ": True, "NUM_FILTERS": [PILLAR_FEATURES]}
RAW_POINT_FEATURES = 4  # x, y, z and intensity, before PillarVFE decorates them
BACKBONE_CONFIG = {
    "LAYER_NUMS": list(BACKBONE_LAYERS),
    "LAYER_STRIDES": list(BACKBONE_STRIDES),
    "NUM_FILTERS": list(BACKBONE_FILTERS),
    "UPSAMPLE_STRIDES": list(UPSAMPLE_STRIDES),
    "NUM_UPSAMPLE_FILTERS": list(UPSAMPLE_FILTERS),
}

# The checkpoint names OpenPCDet's parameters its own way. Each pattern maps one of its names to OpenPCDet's.
# A backbone block's layer j holds OpenPCDet's convolution at index 3j - 2 and its batch norm at 3j - 1, after the
# zero padding at index 0.
CHECKPOINT_NAMES = (
    (r"vfe\.pfn_layers\.0\.mlp\.lins\.0\.(.+)", lambda m: f"vfe.pfn_layers.0.linear.{m[1]}"),
    (r"vfe\.pfn_layers\.0\.mlp\.norms\.0\.module\.(.+)", lambda m: f"vfe.pfn_layers.0.norm.{m[1]}"),
    (r"backbone\.blocks\.(\d+)\.(\d+)\.conv\.(.+)", lambda m: f"backbone_2d.blocks.{m[1]}.{3 * int(m[2]) - 2}.{m[3]}"),
    (r"backbone\.blocks\.(\d+)\.(\d+)\.norm\.(.+)", lambda m: f"backbone_2d.blocks.{m[1]}.{3 * int(m[2]) - 1}.{m[3]}"),
    (r"backbone\.deblocks\.(\d+)\.conv\.(.+)", lambda m: f"backbone_2d.deblocks.{m[1]}.0.{m[2]}"),
    (r"backbone\.deblocks\.(\d+)\.norm\.(.+)", lambda m: f"backbone_2d.deblocks.{m[1]}.1.{m[2]}"),
    (r"head\.(conv_cls|conv_box|conv_dir_cls)\.(.+)", lambda m: f"dense_head.{m[1]}.{m[2]}"),
)
# Seeds of the synthetic inputs that check the export; each draws pillars and a canvas.
SEEDS = range(485, 488)
# Pillars in a synthetic input, about as many as a cropped KITTI scan holds.
SYNTHETIC_PILLARS = 8000
# The largest difference from OpenPCDet's layers the export may show. OpenPCDet decorates the points in float32,
# whose offsets differ from decorate's by up to 8e-6 m, and the layer scales an offset by up to 28 after its batch
# norm, so pfn differs by up to 3e-4. A float32 graph differs otherwise only in the order of its sums, and the
# backbone sums over 2,304 values per output.
PFN_TOLERANCE = 1e-3
BACKBONE_TOLERANCE = 1e-3


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported PointPillars graph: {message}")


def openpcdet_name(name: str) -> str:
    """OpenPCDet's name of a checkpoint parameter."""
    for pattern, replacement in CHECKPOINT_NAMES:
        match = re.fullmatch(pattern, name)
        if match:
            return replacement(match)
    raise ValueError(f"checkpoint parameter {name!r} has no OpenPCDet name")


class _Config(dict):
    """An OpenPCDet model config: a dict whose keys read as attributes, as EasyDict reads them."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error


def load_upstream(directory: Path) -> types.SimpleNamespace:
    """Import OpenPCDet's pillar_vfe.py and base_bev_backbone.py from the fetched file set."""
    missing = [name for name in UPSTREAM_CODE if not (directory / name).is_file()]
    _require(not missing, f"OpenPCDet's {', '.join(missing)} must sit beside the checkpoint")
    package = types.ModuleType(UPSTREAM_PACKAGE)
    package.__path__ = [str(directory)]
    sys.modules[UPSTREAM_PACKAGE] = package
    try:
        return types.SimpleNamespace(
            pillar_vfe=importlib.import_module(f"{UPSTREAM_PACKAGE}.pillar_vfe"),
            base_bev_backbone=importlib.import_module(f"{UPSTREAM_PACKAGE}.base_bev_backbone"),
        )
    finally:
        for name in [name for name in sys.modules if name.partition(".")[0] == UPSTREAM_PACKAGE]:
            del sys.modules[name]


def openpcdet_pointpillars(upstream: types.SimpleNamespace):
    """OpenPCDet's PointPillars layers that hold weights, under OpenPCDet's parameter names."""
    from torch import nn

    class AnchorHeadSingle(nn.Module):
        """The three convolutions of pcdet/models/dense_heads/anchor_head_single.py."""

        def __init__(self):
            super().__init__()
            features = sum(UPSAMPLE_FILTERS)
            self.conv_cls = nn.Conv2d(features, ANCHORS_PER_CELL * len(CLASSES), 1)
            self.conv_box = nn.Conv2d(features, ANCHORS_PER_CELL * BOX_CODE_SIZE, 1)
            self.conv_dir_cls = nn.Conv2d(features, ANCHORS_PER_CELL * DIRECTION_BINS, 1)

    class PointPillars(nn.Module):
        def __init__(self):
            super().__init__()
            self.vfe = upstream.pillar_vfe.PillarVFE(
                _Config(VFE_CONFIG), num_point_features=RAW_POINT_FEATURES, voxel_size=VOXEL_SIZE,
                point_cloud_range=POINT_CLOUD_RANGE,
            )
            self.backbone_2d = upstream.base_bev_backbone.BaseBEVBackbone(_Config(BACKBONE_CONFIG), PILLAR_FEATURES)
            self.dense_head = AnchorHeadSingle()

    return PointPillars()


def load_pointpillars(checkpoint: Path):
    """Return OpenPCDet's PointPillars layers, from its code beside the checkpoint, with the checkpoint's weights."""
    from safetensors.torch import load_file

    pointpillars = openpcdet_pointpillars(load_upstream(Path(checkpoint).parent))
    weights = {openpcdet_name(name): value for name, value in load_file(str(checkpoint)).items()}
    pointpillars.load_state_dict(weights, strict=True)
    return pointpillars.eval()


def mla_graphs(pointpillars):
    """The two graphs the MLA runs, built from OpenPCDet's layers."""
    import torch
    from torch import nn

    class PillarFeatureNet(nn.Module):
        """The PFN layer on [1, 10, pillars, points], which the MLA reads channels-last as the voxelizer writes it."""

        def __init__(self, layer):
            super().__init__()
            # The linear layer as a 1x1 convolution: as a MatMul, the compiler stayed over 15 minutes in "Allocating
            # memory for IFM/OFM tensors" and was stopped.
            self.conv = nn.Conv2d(POINT_FEATURES, PILLAR_FEATURES, 1, bias=False)
            self.conv.weight.data = layer.linear.weight.data[:, :, None, None].clone()
            self.norm = nn.BatchNorm2d(PILLAR_FEATURES, eps=BATCH_NORM_EPS)
            self.norm.load_state_dict(layer.norm.state_dict())

        def forward(self, pillars):
            features = torch.relu(self.norm(self.conv(pillars)))
            return nn.functional.max_pool2d(features, kernel_size=(1, POINTS_PER_PILLAR))

    class Backbone(nn.Module):
        """OpenPCDet's BaseBEVBackbone and the anchor head's convolutions, which return channels-first heads."""

        def __init__(self, backbone, head):
            super().__init__()
            self.backbone, self.head = backbone, head

        def forward(self, canvas):
            features = self.backbone({"spatial_features": canvas})["spatial_features_2d"]
            return self.head.conv_cls(features), self.head.conv_box(features), self.head.conv_dir_cls(features)

    return {
        "pfn": PillarFeatureNet(pointpillars.vfe.pfn_layers[0]).eval(),
        "backbone": Backbone(pointpillars.backbone_2d, pointpillars.dense_head).eval(),
    }


def synthetic_voxels(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Seeded raw pillars as OpenPCDet's voxelizer writes them: SYNTHETIC_PILLARS pillars of [32, 4] points (x, y, z,
    intensity, every unused slot zero), each pillar's point count, and its grid row and column.

    Each pillar sits in its own random grid cell and holds 1 to 32 points.
    """
    rng = np.random.default_rng(seed)
    cells = rng.choice(GRID_ROWS * GRID_COLS, size=SYNTHETIC_PILLARS, replace=False)
    rows, cols = np.divmod(cells, GRID_COLS)
    counts = np.minimum(rng.geometric(0.4, SYNTHETIC_PILLARS), POINTS_PER_PILLAR)
    x_min, y_min, z_min, _, _, z_max = POINT_CLOUD_RANGE
    corner = np.stack([x_min + cols * VOXEL_SIZE[0], y_min + rows * VOXEL_SIZE[1]], axis=-1)
    xy = corner[:, None, :] + rng.random((SYNTHETIC_PILLARS, POINTS_PER_PILLAR, 2)) * VOXEL_SIZE[:2]
    z = np.clip(rng.normal(-1.2, 0.7, (SYNTHETIC_PILLARS, POINTS_PER_PILLAR, 1)), z_min, z_max - 0.01)
    intensity = rng.random((SYNTHETIC_PILLARS, POINTS_PER_PILLAR, 1))
    used = (np.arange(POINTS_PER_PILLAR)[None, :] < counts[:, None])[..., None]
    points = np.concatenate([xy, z, intensity], axis=-1) * used
    return points.astype(np.float32), counts, rows, cols


def decorate(points: np.ndarray, counts: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """The README's decoration of raw pillars, in pfn's input layout: x, y, z and intensity, then each point's offset
    from its pillar's point mean and from its pillar's centre, with every unused point slot and pillar zero."""
    x_min, y_min, z_min = POINT_CLOUD_RANGE[:3]
    xyz = points[..., :3].astype(np.float64)
    used = (np.arange(POINTS_PER_PILLAR)[None, :] < counts[:, None])[..., None]
    mean = (xyz * used).sum(axis=1, keepdims=True) / counts[:, None, None]
    centre = np.stack([
        x_min + (cols + 0.5) * VOXEL_SIZE[0],
        y_min + (rows + 0.5) * VOXEL_SIZE[1],
        np.full(len(counts), z_min + VOXEL_SIZE[2] / 2),
    ], axis=-1)[:, None, :]
    decorated = np.concatenate([points, xyz - mean, xyz - centre], axis=-1) * used
    pillars = np.zeros((MAX_PILLARS, POINTS_PER_PILLAR, POINT_FEATURES), dtype=np.float32)
    pillars[: len(counts)] = decorated
    return np.ascontiguousarray(pillars.transpose(2, 0, 1)[None])


def synthetic_pillars(seed: int) -> np.ndarray:
    """Seeded decorated pillars in pfn's input layout; the pillars after SYNTHETIC_PILLARS are zero."""
    return decorate(*synthetic_voxels(seed))


def synthetic_canvas(seed: int) -> np.ndarray:
    """A seeded bird's-eye-view canvas in backbone's input layout: SYNTHETIC_PILLARS cells hold non-negative
    features, as the ReLU and maximum of the pillar feature network leave them, and every other cell is zero."""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((PILLAR_FEATURES, GRID_ROWS * GRID_COLS), dtype=np.float32)
    cells = rng.choice(GRID_ROWS * GRID_COLS, size=SYNTHETIC_PILLARS, replace=False)
    features = rng.exponential(0.3, (PILLAR_FEATURES, SYNTHETIC_PILLARS))
    canvas[:, cells] = features * (rng.random(features.shape) < 0.6)
    return canvas.reshape(INPUTS["backbone"]["bev"])


SYNTHETIC_INPUTS = {"pfn": synthetic_pillars, "backbone": synthetic_canvas}


def validate_export(path: Path, component_id: str) -> None:
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)
    interface = {**INPUTS[component_id], **OUTPUTS[component_id]}
    values = [*model.graph.input, *model.graph.output]
    _require([value.name for value in values] == list(interface), f"expected inputs and outputs {list(interface)}")
    for value in values:
        tensor = value.type.tensor_type
        shape = [dimension.dim_value for dimension in tensor.shape.dim]
        _require(
            tensor.elem_type == onnx.TensorProto.FLOAT and shape == interface[value.name],
            f"{value.name} must be float32 {interface[value.name]}, found type {tensor.elem_type} {shape}",
        )
    _require(
        not any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer),
        "every weight must be inside the file",
    )


def _export(module, component_id: str, path: Path) -> None:
    """Export one graph at its fixed shapes; onnxsim folds the batch norms and the zero padding into the
    convolutions."""
    import torch
    from onnxsim import simplify

    sample = tuple(torch.from_numpy(SYNTHETIC_INPUTS[component_id](SEEDS.start)) for _ in INPUTS[component_id])
    with torch.inference_mode():
        torch.onnx.export(
            module, sample, str(path), input_names=list(INPUTS[component_id]),
            output_names=list(OUTPUTS[component_id]), opset_version=onnx_opset_version(),
            do_constant_folding=True, dynamo=False,
        )
    simplified, checked = simplify(onnx.load(str(path)))
    _require(checked, f"onnxsim could not check the simplified {component_id} graph")
    onnx.save(simplified, str(path))
    validate_export(path, component_id)


def prepare_model(checkpoint: Path, output_dir: Path) -> list[Path]:
    """Export pfn.onnx and backbone.onnx from the checkpoint into output_dir; return their paths in that order."""
    import torch

    torch.set_num_threads(4)
    graphs = mla_graphs(load_pointpillars(checkpoint))
    paths = []
    for component_id in COMPONENT_IDS:
        path = output_dir / GRAPHS[component_id]
        _export(graphs[component_id], component_id, path)
        paths.append(path)
    return paths


def upstream_parity_errors(pointpillars, graphs: list[Path]) -> dict[str, float]:
    """Run OpenPCDet's layers and each exported graph on the seeded inputs; return each graph's largest error.

    OpenPCDet's PillarVFE decorates the raw points itself, so the pfn check also checks decorate.
    """
    import onnxruntime as ort
    import torch

    sessions = {
        component_id: ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
        for component_id, graph in zip(COMPONENT_IDS, graphs, strict=True)
    }
    errors = {"pfn": 0.0, "backbone": 0.0}
    for seed in SEEDS:
        points, counts, rows, cols = synthetic_voxels(seed)
        # OpenPCDet's voxel coordinates are (batch, z, y, x) cells; every pillar spans the one z cell.
        coords = np.stack([np.zeros_like(rows), np.zeros_like(rows), rows, cols], axis=-1)
        voxels = {
            "voxels": torch.from_numpy(points),
            "voxel_num_points": torch.from_numpy(counts),
            "voxel_coords": torch.from_numpy(coords),
        }
        with torch.inference_mode():
            expected = pointpillars.vfe(voxels)["pillar_features"].numpy()  # [pillars, 64]
        (actual,) = sessions["pfn"].run(None, {"pillars": decorate(points, counts, rows, cols)})
        actual = actual[0, :, :SYNTHETIC_PILLARS, 0].T
        np.testing.assert_allclose(actual, expected, rtol=PFN_TOLERANCE, atol=PFN_TOLERANCE)
        errors["pfn"] = max(errors["pfn"], float(np.abs(actual - expected).max()))

        canvas = synthetic_canvas(seed)
        with torch.inference_mode():
            features = pointpillars.backbone_2d({"spatial_features": torch.from_numpy(canvas)})["spatial_features_2d"]
            head = pointpillars.dense_head
            heads = [conv(features).numpy() for conv in (head.conv_cls, head.conv_box, head.conv_dir_cls)]
        for expected, actual in zip(heads, sessions["backbone"].run(None, {"bev": canvas}), strict=True):
            np.testing.assert_allclose(actual, expected, rtol=BACKBONE_TOLERANCE, atol=BACKBONE_TOLERANCE)
            errors["backbone"] = max(errors["backbone"], float(np.abs(actual - expected).max()))
    return errors
