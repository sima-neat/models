"""Rebuild DINOv3 ConvNeXt Large with tanh-form GELUs and sliced stage-0 MLPs and export ONNX for convert.py."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import fold_constants, synthetic_input, validate_export

DEPTHS = (3, 3, 27, 3)
WIDTHS = (192, 384, 768, 1536)
HIDDEN_SIZE = WIDTHS[-1]
PATCHES = 49
INPUT = "pixel_values"
OUTPUTS = ("class_embedding", "patch_embeddings")
INTERFACE = {INPUT: [1, 3, 224, 224], OUTPUTS[0]: [1, HIDDEN_SIZE], OUTPUTS[1]: [1, PATCHES, HIDDEN_SIZE]}
# timm's LayerNorm and LayerNorm2d default.
EPSILON = 1e-6
# GELU's tanh approximation, x * sigmoid(GELU_SCALE * (x + GELU_CUBIC * x^3)), avoids BF16 erf fidelity loss
# in the compiler (0.9999/0.9995 vs 0.9951/0.9758 on ConvNeXt Large w16a16).
GELU_SCALE = 2 * math.sqrt(2 / math.pi)
GELU_CUBIC = 0.044715
# The seed of the input torch traces the export with.
EXPORT_SEED = 123
# Slice stage 0's 192 -> 768 -> 192 MLPs into four 192-channel parts so the compiler does not auto-split them
# (w8a16 on-device cosine rises from 0.515/0.377 to 0.9987/0.9920 and w16a16 MLA time drops from 29515 to 27977 us).
MLP_SLICES = (4, 1, 1, 1)


def prepare_model(source: Path, output_dir: Path) -> Path:
    import torch

    network = load_network(source)
    output = output_dir / "model.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            network,
            (torch.from_numpy(synthetic_input(EXPORT_SEED, INTERFACE[INPUT])),),
            str(output),
            input_names=[INPUT],
            output_names=list(OUTPUTS),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    fold_constants(output, {INPUT: INTERFACE[INPUT]})
    validate_export(output, {INPUT: INTERFACE[INPUT]}, {name: INTERFACE[name] for name in OUTPUTS})
    return output


def load_network(checkpoint: Path) -> Any:
    from safetensors.torch import load_file

    network = build_network()
    # strict=True raises on any missing or unexpected weight.
    network.load_state_dict(load_file(checkpoint), strict=True)
    return network.eval()


def build_network() -> Any:
    """timm's convnext_large with num_classes=0 and tanh-form GELUs, returning the class and patch embeddings. torch is
    imported here so the tests can load this script without it."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class LayerNorm2d(nn.LayerNorm):
        """A LayerNorm over the channels of an NCHW map, as timm's LayerNorm2d."""

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    def gelu(x: torch.Tensor) -> torch.Tensor:
        # In this order the compiler fuses x * x * (GELU_CUBIC * GELU_SCALE) + GELU_SCALE into one multiply-add.
        # Spelled x * sigmoid(x * (a + b * x * x)) instead, it quantizes to one operation more. On the board the
        # ConvNeXt Tiny w16a16 MLA stage took 3116 us with either spelling, measured alternately in one session, so the
        # shorter form stays.
        return x * torch.sigmoid(x * (x * x * (GELU_CUBIC * GELU_SCALE) + GELU_SCALE))

    class Mlp(nn.Module):
        def __init__(self, width: int, slices: int) -> None:
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)
            self.slices = slices

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.slices == 1:
                return self.fc2(gelu(self.fc1(x)))
            size = self.fc1.out_features // self.slices
            parts = [slice(start, start + size) for start in range(0, self.fc1.out_features, size)]
            # fc2's bias goes with the first slice.
            outputs = [
                F.linear(
                    gelu(F.linear(x, self.fc1.weight[part], self.fc1.bias[part])),
                    self.fc2.weight[:, part],
                    self.fc2.bias if index == 0 else None,
                )
                for index, part in enumerate(parts)
            ]
            total = outputs[0]
            for output in outputs[1:]:
                total = total + output
            return total

    class Block(nn.Module):
        """A depthwise 7x7 convolution, then a LayerNorm and MLP over the channels of each position, scaled and added
        to the input."""

        def __init__(self, width: int, slices: int) -> None:
            super().__init__()
            self.conv_dw = nn.Conv2d(width, width, 7, padding=3, groups=width)
            self.norm = nn.LayerNorm(width, eps=EPSILON)
            self.mlp = Mlp(width, slices)
            self.gamma = nn.Parameter(torch.ones(width))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.mlp(self.norm(self.conv_dw(x).permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
            return x + y * self.gamma.reshape(1, -1, 1, 1)

    class Stage(nn.Module):
        def __init__(self, index: int) -> None:
            super().__init__()
            width = WIDTHS[index]
            if index:
                self.downsample = nn.Sequential(
                    LayerNorm2d(WIDTHS[index - 1], eps=EPSILON), nn.Conv2d(WIDTHS[index - 1], width, 2, stride=2)
                )
            else:
                self.downsample = nn.Identity()
            self.blocks = nn.Sequential(*(Block(width, MLP_SLICES[index]) for _ in range(DEPTHS[index])))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.blocks(self.downsample(x))

    class Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = LayerNorm2d(HIDDEN_SIZE, eps=EPSILON)

    class ConvNeXt(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(3, WIDTHS[0], 4, stride=4), LayerNorm2d(WIDTHS[0], eps=EPSILON))
            self.stages = nn.Sequential(*(Stage(index) for index in range(len(DEPTHS))))
            self.head = Head()

        def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            features = self.stages(self.stem(pixel_values))
            class_embedding = self.head.norm(features.mean((2, 3), keepdim=True)).flatten(1)
            return class_embedding, self.head.norm(features).flatten(2).transpose(1, 2)

    return ConvNeXt()
