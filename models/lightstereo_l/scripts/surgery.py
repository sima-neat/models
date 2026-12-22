"""Rebuild LightStereo-L for the MLA (correlation, padding, instance norm, regression, upsampling) and export to ONNX.

convert.py calls prepare_model and verifies parity against OpenStereo. compile.py imports the interface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import fold_constants, validate_export
from scene_flow import HEIGHT, INPUT, WIDTH

# cfgs/lightstereo/lightstereo_l_sceneflow.yaml pads each view to 544x960 above its first row (RightTopPad).
PADDED_HEIGHT = 544
TOP_PAD = PADDED_HEIGHT - HEIGHT
# The same config sets MAX_DISP 192, so the quarter-resolution cost volume holds 48 disparity bins.
MAX_DISP = 192
BINS = MAX_DISP // 4
# It also sets AGGREGATION_BLOCKS [8, 16, 32], the residual blocks the cost aggregation runs at quarter, eighth
# and sixteenth resolution, and EXPANSE_RATIO 8, how much wider each block's hidden layer is than its input.
AGGREGATION_BLOCKS = (8, 16, 32)
EXPANSION = 8
OUTPUT = "disparity"
INTERFACE = {INPUT: [1, 3, HEIGHT, 2 * WIDTH], OUTPUT: [1, 1, HEIGHT, WIDTH]}
# Upstream's cost volume writes slices in place and its upsampling unfolds patches, which export as ScatterND and
# index arithmetic the MLA cannot run. Edge-mode Pad and INT8 InstanceNormalization do not compile either.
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
}


def prepare_model(checkpoint: Path, output_dir: Path) -> Path:
    """Export the rewritten network from the OpenStereo checkpoint to output_dir/model.onnx and return its path."""
    import torch

    torch.set_num_threads(4)
    output_path = output_dir / "model.onnx"
    network = side_by_side(load_network(checkpoint, export=True))
    with torch.inference_mode():
        torch.onnx.export(
            network,
            (torch.zeros(INTERFACE[INPUT]),),
            output_path,
            input_names=[INPUT],
            output_names=[OUTPUT],
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    fold_constants(output_path, {INPUT: INTERFACE[INPUT]})
    validate_export(output_path, {INPUT: INTERFACE[INPUT]}, {OUTPUT: INTERFACE[OUTPUT]}, forbidden_ops=FORBIDDEN_OPS)
    return output_path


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
    """Build LightStereo-L with OpenStereo's module names and timm's MobileNetV2 names, so its weights load strictly.

    With ``export`` the forward pass uses the exact rewrites, otherwise OpenStereo's own operations as reference.
    """
    from collections import OrderedDict
    from functools import partial

    import torch
    from torch import nn
    from torch.nn import functional as F

    class InvertedResidual(nn.Module):
        """timm's MobileNetV2 InvertedResidual at expansion 6: pointwise, depthwise 3x3, linear pointwise."""

        def __init__(self, cin: int, cout: int, stride: int) -> None:
            super().__init__()
            hidden = cin * 6
            self.conv_pw, self.bn1 = nn.Conv2d(cin, hidden, 1, bias=False), nn.BatchNorm2d(hidden)
            self.conv_dw = nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False)
            self.bn2 = nn.BatchNorm2d(hidden)
            self.conv_pwl, self.bn3 = nn.Conv2d(hidden, cout, 1, bias=False), nn.BatchNorm2d(cout)
            self.residual = stride == 1 and cin == cout

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            hidden = F.relu6(self.bn2(self.conv_dw(F.relu6(self.bn1(self.conv_pw(x))))))
            feature = self.bn3(self.conv_pwl(hidden))
            return x + feature if self.residual else feature

    class DepthwiseSeparable(nn.Module):
        """timm's MobileNetV2 first block: depthwise 3x3, then a linear pointwise convolution."""

        def __init__(self, cin: int, cout: int) -> None:
            super().__init__()
            self.conv_dw, self.bn1 = nn.Conv2d(cin, cin, 3, 1, 1, groups=cin, bias=False), nn.BatchNorm2d(cin)
            self.conv_pw, self.bn2 = nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn2(self.conv_pw(F.relu6(self.bn1(self.conv_dw(x)))))

    def stage(cin: int, cout: int, stride: int, repeats: int) -> nn.Sequential:
        rest = (InvertedResidual(cout, cout, 1) for _ in range(repeats - 1))
        return nn.Sequential(InvertedResidual(cin, cout, stride), *rest)

    class Basic(nn.Module):
        """OpenStereo's BasicConv2d and BasicDeconv2d: a bias-free layer, then optional norm and activation."""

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

    leaky = partial(nn.LeakyReLU, negative_slope=0.2, inplace=True)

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

    class MobileV2Residual(nn.Module):
        def __init__(self, cin: int, cout: int, stride: int) -> None:
            super().__init__()
            hidden = cin * EXPANSION
            self.residual = stride == 1 and cin == cout
            self.pwconv = nn.Sequential(nn.Conv2d(cin, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU6())
            self.dwconv = nn.Sequential(
                nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False), nn.BatchNorm2d(hidden), nn.ReLU6()
            )
            self.pwliner = nn.Sequential(nn.Conv2d(hidden, cout, 1, bias=False), nn.BatchNorm2d(cout))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feature = self.pwliner(self.dwconv(self.pwconv(x)))
            return x + feature if self.residual else feature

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
        def __init__(self, channels: int, image_channels: list[int]) -> None:
            super().__init__()
            c = channels
            quarter, eighth, sixteenth = AGGREGATION_BLOCKS
            self.conv0 = nn.Sequential(*(MobileV2Residual(c, c, 1) for _ in range(quarter)))
            # conv1 and conv3 halve the resolution, and each counts as the first block of its scale.
            self.conv1 = MobileV2Residual(c, c * 2, 2)
            self.conv2 = nn.Sequential(*(MobileV2Residual(c * 2, c * 2, 1) for _ in range(eighth - 1)))
            self.conv3 = MobileV2Residual(c * 2, c * 4, 2)
            self.conv4 = nn.Sequential(*(MobileV2Residual(c * 4, c * 4, 1) for _ in range(sixteenth - 1)))
            self.conv5 = nn.Sequential(
                nn.ConvTranspose2d(c * 4, c * 2, 3, padding=1, output_padding=1, stride=2, bias=False),
                nn.BatchNorm2d(c * 2),
            )
            self.conv6 = nn.Sequential(
                nn.ConvTranspose2d(c * 2, c, 3, padding=1, output_padding=1, stride=2, bias=False), nn.BatchNorm2d(c)
            )
            self.redir1 = MobileV2Residual(c, c, 1)
            self.redir2 = MobileV2Residual(c * 2, c * 2, 1)
            self.att0 = AttentionModule(c, image_channels[0])
            self.att2 = AttentionModule(c * 2, image_channels[1])
            self.att4 = AttentionModule(c * 4, image_channels[2])

        def forward(self, cost: torch.Tensor, features: list[torch.Tensor]) -> torch.Tensor:
            x = self.att0(self.conv0(cost), features[0])
            conv2 = self.att2(self.conv2(self.conv1(x)), features[1])
            conv4 = self.att4(self.conv4(self.conv3(conv2)), features[2])
            conv5 = F.relu(self.conv5(conv4) + self.redir2(conv2))
            return F.relu(self.conv6(conv5) + self.redir1(x))

    class Backbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # timm's mobilenetv2_100 up to its 160-channel stage, under the names upstream gives its blocks.
            self.conv_stem, self.bn1 = nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32)
            self.block0 = nn.Sequential(DepthwiseSeparable(32, 16))
            self.block1, self.block2 = stage(16, 24, 2, 2), stage(24, 32, 2, 3)
            # Upstream slices timm's blocks[3:5], which keeps their indices as module names.
            self.block3 = nn.Sequential(OrderedDict([("3", stage(32, 64, 2, 4)), ("4", stage(64, 96, 1, 3))]))
            self.block4 = stage(96, 160, 2, 3)
            self.fpn_layer4, self.fpn_layer3, self.fpn_layer2 = FPNLayer(160, 96), FPNLayer(96, 32), FPNLayer(32, 24)
            # Upstream pads this convolution by replicating edges. The export pads explicitly instead.
            padding = {"padding": 0} if export else {"padding": 1, "padding_mode": "replicate"}
            self.out_conv = conv(24, 24, instance_norm, kernel_size=3, **padding)

        def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
            c2 = self.block1(self.block0(F.relu6(self.bn1(self.conv_stem(image)))))
            c3 = self.block2(c2)
            c4 = self.block3(c3)
            p4 = self.fpn_layer4(self.block4(c4), c4)
            p3 = self.fpn_layer3(p4, c3)
            p2 = self.fpn_layer2(p3, c2)
            return [self.out_conv(edge_pad(p2) if export else p2), p3, p4]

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

    class LightStereo(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = Backbone()
            self.cost_agg = Aggregation(BINS, [24, 32, 96])
            self.refine_1 = nn.Sequential(
                conv(24, 24, instance_norm, nn.LeakyReLU, kernel_size=3, padding=1),
                conv(24, 24, instance_norm, nn.ReLU, kernel_size=3, padding=1),
            )
            self.stem_2 = nn.Sequential(
                conv(3, 16, nn.BatchNorm2d, nn.LeakyReLU, kernel_size=3, stride=2, padding=1),
                conv(16, 16, nn.BatchNorm2d, nn.ReLU, kernel_size=3, padding=1),
            )
            self.refine_2 = FPNLayer(24, 16)
            self.refine_3 = deconv(16, 9, kernel_size=4, stride=2, padding=1)
            bins = torch.arange(BINS, dtype=torch.float32)
            self.register_buffer("bins", bins.view(1, BINS, 1, 1), persistent=False)

        def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
            features_left, features_right = self.backbone(left), self.backbone(right)
            cost = correlation(features_left[0], features_right[0])
            prob = F.softmax(self.cost_agg(cost, features_left), dim=1)
            weights = F.softmax(self.refine_3(self.refine_2(self.refine_1(features_left[0]), self.stem_2(left))), 1)
            if not export:
                disp = (prob * self.bins).sum(1, keepdim=True) * 4.0
                b, _, h, w = disp.shape
                unfolded = F.unfold(disp, kernel_size=3, padding=1).reshape(b, 9, h, w)
                return (F.interpolate(unfolded, (h * 4, w * 4), mode="nearest") * weights).sum(1).unsqueeze(1)
            return centred_readout(prob, weights)

    return LightStereo()


def load_network(checkpoint: Path, export: bool) -> Any:
    """Build the network and load the OpenStereo checkpoint's state dict, which it keeps under model_state."""
    import torch

    network = build_network(export)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state"]
    network.load_state_dict(state, strict=True)
    return network.eval()


def side_by_side(network: Any) -> Any:
    """Wrap the two-view network so it takes one 540x1920 [left | right] frame and returns a 540x960 disparity.

    The top row repeated TOP_PAD times above the frame is RightTopPad's edge padding of both views at once.
    """
    import torch

    class SideBySide(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.network = network

        def forward(self, stereo: torch.Tensor) -> torch.Tensor:
            padded = torch.cat([stereo[:, :, :1]] * TOP_PAD + [stereo], 2)
            disparity = self.network(padded[..., :WIDTH], padded[..., WIDTH:])
            return disparity[:, :, TOP_PAD:]

    return SideBySide().eval()
