"""Rebuild LAS2-M for the MLA (correlation, padding, instance norm, regression, upsampling) and export to ONNX.

convert.py calls prepare_model and verifies parity against upstream's operations. compile.py imports the interface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import fold_constants, validate_export
from scene_flow import HEIGHT, INPUT, MAX_DISPARITY, WIDTH

# The quarter-resolution cost volume holds one bin per 4 pixels of disparity.
BINS = MAX_DISPARITY // 4
OUTPUT = "disparity"
# Upstream unfolds the right features and the disparity into patches, which exports as index arithmetic the MLA cannot
# run. Edge-mode Pad and INT8 InstanceNormalization do not compile either.
FORBIDDEN_OPS = {
    "ScatterND",
    "Gather",
    "GatherND",
    "Where",
    "Range",
    "Expand",
    "ConstantOfShape",
    "Shape",
    "Pad",
    "InstanceNormalization",
    "BatchNormalization",
}


def interface(width: int = WIDTH) -> dict[str, list[int]]:
    """The input and output shapes of the graph for views of this width."""
    return {INPUT: [1, 3, 2 * HEIGHT, width], OUTPUT: [1, 1, HEIGHT, width]}


def graph_name(width: int = WIDTH) -> str:
    """The file conversion.outputs declares for views of this width."""
    return "model.onnx" if width == WIDTH else f"model_{width}.onnx"


def prepare_model(checkpoint: Path, output_dir: Path, width: int = WIDTH) -> Path:
    """Export the rewritten network from the upstream checkpoint to output_dir for views of this width and return the
    graph's path. The weights do not depend on the width."""
    import torch

    torch.set_num_threads(4)
    output_path = output_dir / graph_name(width)
    shapes = interface(width)
    network = stacked(load_network(checkpoint, export=True))
    with torch.inference_mode():
        torch.onnx.export(
            network,
            (torch.zeros(shapes[INPUT]),),
            output_path,
            input_names=[INPUT],
            output_names=[OUTPUT],
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    fold_constants(output_path, {INPUT: shapes[INPUT]})
    validate_export(output_path, {INPUT: shapes[INPUT]}, {OUTPUT: shapes[OUTPUT]}, forbidden_ops=FORBIDDEN_OPS)
    return output_path


# Copied from models/lightstereo_s/scripts/surgery.py
def centred_readout(prob: Any, weights: Any) -> Any:
    """Turn bin probabilities and upsampling weights into the full-resolution disparity.

    BF16 keeps 8 significant bits, so a disparity of 50 px is rounded to a step of 0.25 px, and a softmax computed in
    it sums to 1 only approximately, which rescales the disparity. The coarse disparity carries both errors, and the
    correction added at the end makes up for them. Where neighbouring disparities are similar the correction is small,
    so rounding barely touches it. At depth edges and image borders it is large, and the final sum is still rounded to
    BF16. The read-out needs BF16 weights, because minus_coarse holds 188 and -1 in one channel, and the single scale
    INT8 gives a channel would turn the -1 into about -1.5.
    """
    import torch
    from torch.nn import functional as F

    # Each bin counts in full-resolution pixels.
    regression = (torch.arange(BINS, dtype=torch.float32) * 4).view(1, BINS, 1, 1)
    minus_coarse = torch.cat([regression, -torch.ones(1, 1, 1, 1)], 1)
    bin_sum, minus_one = torch.ones(1, BINS, 1, 1), -torch.ones(1)
    # Neighbour i of the 3x3 patch: its coarse disparity minus the centre's, plus its residual.
    pick = torch.eye(9).view(9, 1, 3, 3)
    neighbour_offsets = torch.cat([pick - pick[4], pick], 1)
    neighbour_sum = torch.ones(1, 9, 1, 1)

    coarse = F.conv2d(prob, regression)
    # What rounding took from coarse, less the part that comes from prob summing to 1 + excess.
    lost = F.conv2d(torch.cat([prob, coarse], 1), minus_coarse)
    excess = F.conv2d(prob, bin_sum, minus_one)
    residual = lost - coarse * excess

    offsets = F.conv2d(torch.cat([coarse, residual], 1), neighbour_offsets, padding=1)
    weighted = F.interpolate(offsets, scale_factor=4, mode="nearest") * weights
    correction = F.conv2d(weighted, neighbour_sum)

    return F.interpolate(coarse, scale_factor=4, mode="nearest") + correction


def build_network(export: bool) -> Any:
    """Build LAS2-M with upstream's module names and timm's FasterNet-T0 names, so its weights load strictly.

    With ``export`` the forward pass uses the exact rewrites, otherwise upstream's own operations as reference.
    """
    from functools import partial

    import torch
    from torch import nn
    from torch.nn import functional as F

    leaky = partial(nn.LeakyReLU, negative_slope=0.2)

    class PartialConv(nn.Module):
        """FasterNet's partial convolution: a 3x3 convolution of the first quarter of the channels."""

        def __init__(self, dim: int) -> None:
            super().__init__()
            self.sizes = [dim // 4, dim - dim // 4]
            self.partial_conv3 = nn.Conv2d(dim // 4, dim // 4, 3, 1, 1, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mixed, untouched = torch.split(x, self.sizes, 1)
            return torch.cat([self.partial_conv3(mixed), untouched], 1)

    class FasterNetBlock(nn.Module):
        def __init__(self, dim: int, expansion: int) -> None:
            super().__init__()
            hidden = dim * expansion
            self.spatial_mixing = PartialConv(dim)
            self.mlp = nn.Sequential(
                nn.Conv2d(dim, hidden, 1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.GELU(),
                nn.Conv2d(hidden, dim, 1, bias=False),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp(self.spatial_mixing(x))

    class PatchMerging(nn.Module):
        def __init__(self, cin: int, cout: int) -> None:
            super().__init__()
            self.reduction, self.norm = nn.Conv2d(cin, cout, 2, 2, bias=False), nn.BatchNorm2d(cout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.norm(self.reduction(x))

    class Stage(nn.Module):
        def __init__(self, dim: int, depth: int, first: bool) -> None:
            super().__init__()
            self.downsample = nn.Identity() if first else PatchMerging(dim // 2, dim)
            self.blocks = nn.Sequential(*(FasterNetBlock(dim, 2) for _ in range(depth)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.blocks(self.downsample(x))

    class FasterNet(nn.Module):
        """timm's fasternet_t0 up to its last stage, returning each stage's features."""

        def __init__(self) -> None:
            super().__init__()
            self.patch_embed = nn.Module()
            self.patch_embed.proj, self.patch_embed.norm = nn.Conv2d(3, 40, 4, 4, bias=False), nn.BatchNorm2d(40)
            self.stages_0, self.stages_1 = Stage(40, 1, True), Stage(80, 2, False)
            self.stages_2, self.stages_3 = Stage(160, 8, False), Stage(320, 2, False)

        def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
            features = [self.stages_0(self.patch_embed.norm(self.patch_embed.proj(image)))]
            for stage in (self.stages_1, self.stages_2, self.stages_3):
                features.append(stage(features[-1]))
            return features

    class Basic(nn.Module):
        """Upstream's BasicConv2d and BasicDeconv2d: a bias-free layer, then optional norm and activation."""

        def __init__(self, layer: nn.Module, norm: Any = None, act: Any = None) -> None:
            super().__init__()
            channels = layer.out_channels
            self.block = nn.Sequential(layer, *([norm(channels)] if norm else []), *([act()] if act else []))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x)

    def conv(cin: int, cout: int, norm: Any = None, act: Any = None, **kwargs: Any) -> nn.Module:
        return Basic(nn.Conv2d(cin, cout, bias=False, **kwargs), norm, act)

    def deconv(cin: int, cout: int, norm: Any = None, act: Any = None, **kwargs: Any) -> nn.Module:
        return Basic(nn.ConvTranspose2d(cin, cout, bias=False, **kwargs), norm, act)

    class InstanceNorm(nn.Module):
        """nn.InstanceNorm2d without affine or running statistics, written out: the Model Compiler's INT8 lowering
        of InstanceNormalization fails its own simulation check, while these operators compile."""

        def __init__(self, _channels: int, eps: float = 1e-5) -> None:
            super().__init__()
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            centered = x - x.mean(dim=(2, 3), keepdim=True)
            variance = (centered * centered).mean(dim=(2, 3), keepdim=True)
            return centered / torch.sqrt(variance + self.eps)

    instance_norm = InstanceNorm if export else nn.InstanceNorm2d

    class FPNLayer(nn.Module):
        def __init__(self, low: int, high: int) -> None:
            super().__init__()
            self.deconv = deconv(low, high, nn.BatchNorm2d, leaky, kernel_size=4, stride=2, padding=1)
            self.conv = conv(high * 2, high, nn.BatchNorm2d, leaky, kernel_size=3, padding=1)

        def forward(self, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
            return self.conv(torch.cat([high, self.deconv(low)], 1))

    class FeatureNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = FasterNet()
            self.fpn_layer4, self.fpn_layer3, self.fpn_layer2 = FPNLayer(320, 160), FPNLayer(160, 80), FPNLayer(80, 40)
            # Upstream pads this convolution by replicating edges. The export pads explicitly instead.
            padding = {"padding": 0} if export else {"padding": 1, "padding_mode": "replicate"}
            self.out_conv = conv(40, 40, instance_norm, kernel_size=3, **padding)

        def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
            c2, c3, c4, c5 = self.backbone(image)
            p4 = self.fpn_layer4(c5, c4)
            p3 = self.fpn_layer3(p4, c3)
            p2 = self.fpn_layer2(p3, c2)
            return [self.out_conv(edge_pad(p2) if export else p2), p3, p4]

    class Residual(nn.Module):
        """Upstream's FasterNetResidual: a strided projection when the shape changes, then a FasterNet block."""

        def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
            super().__init__()
            project = nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout))
            self.proj = nn.Identity() if stride == 1 and cin == cout else project
            self.block = FasterNetBlock(cout, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(self.proj(x))

    class AttentionModule(nn.Module):
        def __init__(self, dim: int, image_dim: int) -> None:
            super().__init__()
            self.conv0 = nn.Conv2d(image_dim, dim, 1)
            for index, size in enumerate((7, 11, 21)):
                self.add_module(f"conv{index}_1", nn.Conv2d(dim, dim, (1, size), padding=(0, size // 2), groups=dim))
                self.add_module(f"conv{index}_2", nn.Conv2d(dim, dim, (size, 1), padding=(size // 2, 0), groups=dim))
            self.conv3 = nn.Conv2d(dim, dim, 1)

        def forward(self, cost: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
            attention = self.conv0(image)
            strips = [getattr(self, f"conv{i}_2")(getattr(self, f"conv{i}_1")(attention)) for i in range(3)]
            return self.conv3(attention + sum(strips)) * cost

    class Aggregation(nn.Module):
        def __init__(self, c: int, image_channels: list[int]) -> None:
            super().__init__()
            upsampling = {"kernel_size": 3, "stride": 2, "padding": 1, "output_padding": 1, "bias": False}
            self.conv0 = nn.Sequential(*(Residual(c, c) for _ in range(4)))
            self.conv1 = Residual(c, c * 2, 2)
            self.conv2 = nn.Sequential(*(Residual(c * 2, c * 2) for _ in range(7)))
            self.conv3 = Residual(c * 2, c * 4, 2)
            self.conv4 = nn.Sequential(*(Residual(c * 4, c * 4) for _ in range(15)))
            self.conv5 = nn.Sequential(nn.ConvTranspose2d(c * 4, c * 2, **upsampling), nn.BatchNorm2d(c * 2))
            self.conv6 = nn.Sequential(nn.ConvTranspose2d(c * 2, c, **upsampling), nn.BatchNorm2d(c))
            self.redir1, self.redir2 = Residual(c, c), Residual(c * 2, c * 2)
            self.att0 = AttentionModule(c, image_channels[0])
            self.att2 = AttentionModule(c * 2, image_channels[1])
            self.att4 = AttentionModule(c * 4, image_channels[2])

        def forward(self, cost: torch.Tensor, features: list[torch.Tensor]) -> torch.Tensor:
            x = self.att0(self.conv0(cost), features[0])
            conv2 = self.att2(self.conv2(self.conv1(x)), features[1])
            conv4 = self.att4(self.conv4(self.conv3(conv2)), features[2])
            conv5 = F.relu(self.conv5(conv4) + self.redir2(conv2))
            return F.relu(self.conv6(conv5) + self.redir1(x))

    def edge_pad(x: torch.Tensor) -> torch.Tensor:
        """Replicate the outermost row and column, which ONNX would otherwise export as an edge-mode Pad."""
        x = torch.cat([x[:, :, :, :1], x, x[:, :, :, -1:]], 3)
        return torch.cat([x[:, :, :1], x, x[:, :, -1:]], 2)

    def correlation(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """Mean channel product of left and right features shifted by each disparity, zero where none overlaps."""
        if not export:
            volume = left.new_zeros(left.shape[0], BINS, *left.shape[2:])
            for d in range(BINS):
                volume[:, d, :, d:] = (left[:, :, :, d:] * right[:, :, :, : left.shape[3] - d]).mean(dim=1)
            return volume
        # A convolution moves the right features one column further for each disparity and fills with zeros. The Model
        # Compiler runs all slices of one tensor together, so slicing every shift from the same features would hold 48
        # copies at once and move them through DRAM.
        channels = right.shape[1]
        one_column = torch.zeros(channels, 1, 1, 3)
        one_column[..., 0] = 1
        shifted = right
        products = [(left * shifted).mean(dim=1, keepdim=True)]
        for _ in range(1, BINS):
            shifted = F.conv2d(shifted, one_column, padding=(0, 1), groups=channels)
            products.append((left * shifted).mean(dim=1, keepdim=True))
        return torch.cat(products, 1)

    class LiteAnyStereo(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fnet = FeatureNet()
            self.cost_agg = Aggregation(BINS, [40, 80, 160])
            self.refine_1 = nn.Sequential(
                conv(40, 40, instance_norm, nn.LeakyReLU, kernel_size=3, padding=1),
                conv(40, 40, instance_norm, nn.ReLU, kernel_size=3, padding=1),
            )
            self.stem_2 = nn.Sequential(
                conv(3, 16, nn.BatchNorm2d, nn.LeakyReLU, kernel_size=3, stride=2, padding=1),
                conv(16, 16, nn.BatchNorm2d, nn.ReLU, kernel_size=3, padding=1),
            )
            self.refine_2 = FPNLayer(40, 16)
            self.refine_3 = deconv(16, 9, kernel_size=4, stride=2, padding=1)
            bins = torch.arange(BINS, dtype=torch.float32)
            self.register_buffer("bins", bins.view(1, BINS, 1, 1), persistent=False)

        def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
            features_left, features_right = self.fnet(left), self.fnet(right)
            cost = correlation(features_left[0], features_right[0])
            prob = F.softmax(self.cost_agg(cost, features_left), dim=1)
            weights = F.softmax(self.refine_3(self.refine_2(self.refine_1(features_left[0]), self.stem_2(left))), 1)
            if not export:
                disp = (prob * self.bins).sum(1, keepdim=True) * 4.0
                b, _, h, w = disp.shape
                unfolded = F.unfold(disp, kernel_size=3, padding=1).reshape(b, 9, h, w)
                return (F.interpolate(unfolded, (h * 4, w * 4), mode="nearest") * weights).sum(1).unsqueeze(1)
            return centred_readout(prob, weights)

    return LiteAnyStereo()


def load_network(checkpoint: Path, export: bool) -> Any:
    """Build the network and load upstream's checkpoint, which is the state dict itself."""
    import torch

    network = build_network(export)
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    network.eval()
    return fuse_upsampling_norms(network) if export else network


def fuse_upsampling_norms(network: Any) -> Any:
    """Fold each batch normalization after a transposed convolution into its weights, in place.

    The exporter folds the ones after a convolution, and the Model Compiler would quantize the others separately.
    """
    from torch import nn
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    for block in network.modules():
        if isinstance(block, nn.Sequential) and len(block) > 1 and isinstance(block[0], nn.ConvTranspose2d):
            block[0], block[1] = fuse_conv_bn_eval(block[0], block[1], transpose=True), nn.Identity()

    return network


def stacked(network: Any) -> Any:
    """Wrap the two-view network so it takes one 704-row frame, the left view above the right one.

    Rows are contiguous in memory, so two views stored one after the other already are this frame. Views side by side
    would have to be interleaved row by row.
    """
    import torch

    class Stacked(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.network = network

        def forward(self, stereo: torch.Tensor) -> torch.Tensor:
            return self.network(stereo[:, :, :HEIGHT], stereo[:, :, HEIGHT:])

    return Stacked().eval()
