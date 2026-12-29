"""Layers shared by EfficientSAM3's text encoder and image model, on [1, 1, tokens, channels] tensors."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

NORM_EPS = 1e-5
# exp(-1e4) is exactly zero in float32, so this finite bias masks a key like upstream's -inf.
MASKED = -1e4


def constant(value: torch.Tensor) -> nn.Parameter:
    return nn.Parameter(value.detach().clone().float(), requires_grad=False)


def count(state: dict[str, torch.Tensor], prefix: str) -> int:
    """Return how many numbered modules the checkpoint holds under a prefix."""
    return len({key[len(prefix) :].split(".")[0] for key in state if key.startswith(prefix)})


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Return the exact GELU, written out so the compiler does not replace it with its own approximation."""
    return x * (torch.erf(x * 0.7071067811865476) * 0.5 + 0.5)


class Gelu(nn.Module):
    def forward(self, x):
        return gelu(x)


class Linear(nn.Module):
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor) -> None:
        super().__init__()
        self.weight, self.bias = constant(weight), constant(bias)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


def linear(state: dict[str, torch.Tensor], name: str) -> Linear:
    return Linear(state[f"{name}.weight"], state[f"{name}.bias"])


class Norm(nn.Module):
    """LayerNorm over the channels."""

    def __init__(self, state, name):
        super().__init__()
        self.weight, self.bias = constant(state[f"{name}.weight"]), constant(state[f"{name}.bias"])

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, NORM_EPS)


class Mlp(nn.Module):
    def __init__(self, state, name):
        super().__init__()
        layers = f"{name}.layers."
        self.layers = nn.ModuleList(linear(state, f"{layers}{index}") for index in range(count(state, layers)))

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))

        return self.layers[-1](x)


def conv(weight, bias, stride=1, groups=1) -> nn.Conv2d:
    """Return a conv with these weights, padded to keep the size at stride 1."""
    channels, size = weight.shape[1] * groups, weight.shape[2]
    module = nn.Conv2d(channels, weight.shape[0], size, stride, size // 2, groups=groups)
    module.weight, module.bias = constant(weight), constant(bias)

    return module


def plain_conv(state, name) -> nn.Conv2d:
    return conv(state[f"{name}.weight"], state[f"{name}.bias"])


class Attention(nn.Module):
    """Multi-head attention computed channel-first, with 1x1 convs as projections.

    The MLA splits and joins heads along the channels, so [1, channels, 1, tokens] tensors need no reshape between
    the projections and the products. The query projection carries the 1/sqrt(head size) scale.
    """

    def __init__(self, state, name: str, heads: int) -> None:
        super().__init__()
        weight, bias = state[f"{name}.in_proj_weight"], state[f"{name}.in_proj_bias"]
        self.width = weight.shape[1]
        self.head_size = self.width // heads
        scale = torch.ones(3 * self.width)
        scale[: self.width] = self.head_size**-0.5
        self._project(weight * scale[:, None], bias * scale)
        self.output = conv(state[f"{name}.out_proj.weight"][:, :, None, None], state[f"{name}.out_proj.bias"])

    def _project(self, weight, bias):
        weights, biases = weight[:, :, None, None].split(self.width), bias.split(self.width)
        self.q, self.k, self.v = (conv(*pair) for pair in zip(weights, biases, strict=True))

    def forward(self, query, key, value, bias=None):
        q = self.q(query.permute(0, 3, 1, 2))
        k = self.k(key.permute(0, 3, 1, 2))
        v = self.v(value.permute(0, 3, 1, 2))

        return self.attend(q, k, v, bias)

    def attend(self, q, k, v, bias):
        q, k, v = (torch.cat(x.split(self.head_size, dim=1), dim=2) for x in (q, k, v))
        scores = torch.einsum("nchw,nchq->nqhw", q, k)
        if bias is not None:
            scores = scores + bias.permute(0, 3, 1, 2)

        attended = torch.einsum("nchw,nqhc->nqhw", scores.softmax(1), v)
        merged = torch.cat(attended.split(1, dim=2), dim=1)

        return self.output(merged).permute(0, 2, 3, 1)


class SelfAttention(Attention):
    """Attention whose query, key and value are the same tensor, so one conv projects all three."""

    def _project(self, weight, bias):
        self.qkv = conv(weight[:, :, None, None], bias)

    def forward(self, x, bias):
        return self.attend(*self.qkv(x.permute(0, 3, 1, 2)).split(self.width, dim=1), bias)
