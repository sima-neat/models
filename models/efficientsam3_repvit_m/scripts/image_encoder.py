"""EfficientSAM3's image encoder: the RepViT-M1.1 trunk, the student head and the three-level neck.

Every BatchNorm is fused into its conv, and RepViT's parallel token-mixer branches into one conv, as timm does.
"""

from __future__ import annotations

import torch
from layers import NORM_EPS, Gelu, constant, conv, count, gelu, plain_conv
from torch import nn
from torch.nn import functional as F

PREFIX = "backbone.vision_backbone"


class ImageEncoder(nn.Module):
    """Return the image features at 4, 2 and 1 times the token grid."""

    def __init__(self, state, grid):
        super().__init__()
        self.trunk = Trunk(state, f"{PREFIX}.trunk.model")
        self.levels = nn.ModuleList(NeckLevel(state, f"{PREFIX}.convs.{index}", grid) for index in range(3))

    def forward(self, pixel_values):
        x = self.trunk(pixel_values)

        return tuple(level(x) for level in self.levels)


class Trunk(nn.Module):
    """RepViT-M1.1 and the student's head. The neck resamples the 32x32 result to the token grid."""

    def __init__(self, state, name):
        super().__init__()
        body = f"{name}.backbone.model"
        self.stem1 = conv_norm(state, f"{body}.stem.conv1", stride=2)
        self.stem2 = conv_norm(state, f"{body}.stem.conv2", stride=2)
        stages = f"{body}.stages."
        self.stages = nn.Sequential(*(stage(state, f"{stages}{index}") for index in range(count(state, stages))))
        reduce = state[f"{name}.head.0.weight"]
        self.reduce = conv(*fuse_norm(state, f"{name}.head.1", reduce, torch.zeros(reduce.shape[0])))
        self.mix = plain_conv(state, f"{name}.head.3")

    def forward(self, x):
        x = self.stages(self.stem2(gelu(self.stem1(x))))

        return self.mix(gelu(self.reduce(x)))


def stage(state, name) -> nn.Sequential:
    blocks = f"{name}.blocks."
    layers = [TrunkBlock(state, f"{blocks}{index}") for index in range(count(state, blocks))]
    if f"{name}.downsample.spatial_downsample.c.weight" in state:
        layers.insert(0, Downsample(state, f"{name}.downsample"))

    return nn.Sequential(*layers)


class Downsample(nn.Module):
    def __init__(self, state, name):
        super().__init__()
        self.block = TrunkBlock(state, f"{name}.pre_block")
        channels = state[f"{name}.spatial_downsample.c.weight"].shape[0]
        self.spatial = conv_norm(state, f"{name}.spatial_downsample", stride=2, groups=channels)
        self.channel = conv_norm(state, f"{name}.channel_downsample")
        self.mixer = ChannelMixer(state, f"{name}.ffn")

    def forward(self, x):
        x = self.channel(self.spatial(self.block(x)))

        return x + self.mixer(x)


class TrunkBlock(nn.Module):
    def __init__(self, state, name):
        super().__init__()
        self.token_mixer = token_mixer(state, f"{name}.token_mixer")
        has_gate = f"{name}.se.fc1.weight" in state
        self.gate = SqueezeExcite(state, f"{name}.se") if has_gate else nn.Identity()
        self.mixer = ChannelMixer(state, f"{name}.channel_mixer")

    def forward(self, x):
        x = self.gate(self.token_mixer(x))

        return x + self.mixer(x)


class SqueezeExcite(nn.Module):
    def __init__(self, state, name):
        super().__init__()
        self.fc1, self.fc2 = plain_conv(state, f"{name}.fc1"), plain_conv(state, f"{name}.fc2")

    def forward(self, x):
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(x.mean((2, 3), keepdim=True)))))


class ChannelMixer(nn.Module):
    def __init__(self, state, name):
        super().__init__()
        self.conv1, self.conv2 = conv_norm(state, f"{name}.conv1"), conv_norm(state, f"{name}.conv2")

    def forward(self, x):
        return self.conv2(gelu(self.conv1(x)))


def token_mixer(state, name) -> nn.Conv2d:
    """Return RepViT's 3x3 branch, 1x1 branch, identity and outer BatchNorm as one 3x3 depthwise conv."""
    weight = state[f"{name}.conv.c.weight"]
    channels = weight.shape[0]
    weight, bias = fuse_norm(state, f"{name}.conv.bn", weight, torch.zeros(channels))
    pointwise = F.pad(state[f"{name}.conv1.weight"], [1, 1, 1, 1])
    identity = F.pad(torch.ones(channels, 1, 1, 1), [1, 1, 1, 1])
    fused = fuse_norm(state, f"{name}.bn", weight + pointwise + identity, bias + state[f"{name}.conv1.bias"])

    return conv(*fused, groups=channels)


def conv_norm(state, name, stride=1, groups=1) -> nn.Conv2d:
    """Return RepViT's bias-free conv and the BatchNorm behind it as one conv."""
    weight = state[f"{name}.c.weight"]
    fused = fuse_norm(state, f"{name}.bn", weight, torch.zeros(weight.shape[0]))

    return conv(*fused, stride=stride, groups=groups)


def fuse_norm(state, name, weight, bias):
    """Return a conv's weight and bias with the BatchNorm behind it folded in."""
    scale = state[f"{name}.weight"] / torch.sqrt(state[f"{name}.running_var"] + NORM_EPS)

    return weight * scale[:, None, None, None], state[f"{name}.bias"] + (bias - state[f"{name}.running_mean"]) * scale


class NeckLevel(nn.Module):
    """One neck level that runs its leading per-pixel layers before the resize to the token grid.

    Upstream resizes the trunk's 32x32 map first. Bilinear weights sum to 1, so resizing commutes with a per-pixel
    affine layer, and these layers then run on 32x32 pixels instead of the whole grid.
    """

    def __init__(self, state, name, grid):
        super().__init__()
        self.grid = grid
        if f"{name}.dconv_2x2_0.weight" in state:
            self.first = shuffle_conv(state, f"{name}.dconv_2x2_0")
            second = shuffle_conv(state, f"{name}.dconv_2x2_1", f"{name}.conv_1x1")
            rest = [nn.PixelShuffle(2), Gelu(), second, nn.PixelShuffle(2)]
        elif f"{name}.dconv_2x2.weight" in state:
            self.first, rest = shuffle_conv(state, f"{name}.dconv_2x2", f"{name}.conv_1x1"), [nn.PixelShuffle(2)]
        else:
            self.first, rest = plain_conv(state, f"{name}.conv_1x1"), []
        self.rest = nn.Sequential(*rest, plain_conv(state, f"{name}.conv_3x3"))

    def forward(self, x):
        x = F.interpolate(self.first(x), size=(self.grid, self.grid), mode="bilinear", align_corners=False)

        return self.rest(x)


def shuffle_conv(state, transposed, after=None) -> nn.Conv2d:
    """Return a 2x2 stride-2 transposed conv, and an optional 1x1 conv after it, as one 1x1 conv.

    It has four times the output channels, and PixelShuffle(2) turns its result into the transposed conv's.
    """
    weight, bias = state[f"{transposed}.weight"], state[f"{transposed}.bias"]
    if after is not None:
        mix = state[f"{after}.weight"][:, :, 0, 0]
        weight = torch.einsum("oc,icab->ioab", mix, weight)
        bias = mix @ bias + state[f"{after}.bias"]
    inputs, outputs = weight.shape[:2]

    return conv(constant(weight.permute(1, 2, 3, 0).reshape(4 * outputs, inputs, 1, 1)), bias.repeat_interleave(4))
