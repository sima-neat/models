"""Build DINOv3 ConvNeXt Small for the MLA from its timm checkpoint and export it to ONNX.

The network is timm's convnext_small written out in plain PyTorch, with timm's module names so the checkpoint loads
strictly, and the outputs of Meta's DINOv3 ConvNeXt that convert.py checks the export against. One change is for
the compiler: each GELU is its tanh approximation, x * sigmoid(x * (x * x * b + a)). The Model Compiler fuses the
exact erf GELU into one operation whose BF16 erf loses fidelity: quantized to w16a16 by Model Compiler
3.0.0.dev0+develop.2291, the Large model's outputs keep cosine similarity 0.9951 (class) and 0.9758 (patches) with the
exact reference on 16 of the imagenet-2012 cal images at positions 51 to 100 of the seed-42 shuffled order, and 0.9999
and 0.9995 with the tanh form. The tanh form runs as BF16 multiplies, one multiply-add and a sigmoid. In float, on the
seeded inputs convert.py checks, its least cosine similarity with the exact reference is 0.999960.

convert.py calls prepare_model and publishes the graph it returns, which compile.py compiles.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version

DEPTHS = (3, 3, 27, 3)
WIDTHS = (96, 192, 384, 768)
HIDDEN_SIZE = WIDTHS[-1]
PATCHES = 49
INPUT = "pixel_values"
OUTPUTS = ("class_embedding", "patch_embeddings")
INTERFACE = {INPUT: [1, 3, 224, 224], OUTPUTS[0]: [1, HIDDEN_SIZE], OUTPUTS[1]: [1, PATCHES, HIDDEN_SIZE]}
# timm's LayerNorm and LayerNorm2d default.
EPSILON = 1e-6
# GELU's tanh approximation 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3))), written as
# x * sigmoid(GELU_SCALE (x + GELU_CUBIC x^3)).
GELU_SCALE = 2 * math.sqrt(2 / math.pi)
GELU_CUBIC = 0.044715
SEEDS = range(123, 127)


def prepare_model(source: Path, output_dir: Path) -> Path:
    """Rebuild the network from the checkpoint, export it to model.onnx in output_dir with its constants folded, and
    check its interface. Returns the graph's path."""
    import torch

    network = load_network(source)
    graph = output_dir / "model.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            network,
            (torch.from_numpy(synthetic(SEEDS.start)),),
            str(graph),
            input_names=[INPUT],
            output_names=list(OUTPUTS),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    fold_constants(graph)
    validate_export(graph)
    return graph


def build_network() -> Any:
    """timm's convnext_small with num_classes=0 and tanh-form GELUs, returning the class and patch embeddings. torch is
    imported here so the tests can load this script without it."""
    import torch
    from torch import nn

    class LayerNorm2d(nn.LayerNorm):
        """A LayerNorm over the channels of an NCHW map, as timm's LayerNorm2d."""

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    class Mlp(nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.fc1(x)
            # In this order the compiler fuses x * x * (GELU_CUBIC * GELU_SCALE) + GELU_SCALE into one multiply-add.
            # Spelled x * sigmoid(x * (a + b * x * x)) instead, it quantizes to one operation more; on the board
            # the ConvNeXt Tiny w16a16 MLA stage took 3116 us with either spelling, measured alternately in one
            # session, so the shorter form stays.
            return self.fc2(x * torch.sigmoid(x * (x * x * (GELU_CUBIC * GELU_SCALE) + GELU_SCALE)))

    class Block(nn.Module):
        """A depthwise 7x7 convolution, then a LayerNorm and MLP over the channels of each position, scaled and added
        to the input."""

        def __init__(self, width: int) -> None:
            super().__init__()
            self.conv_dw = nn.Conv2d(width, width, 7, padding=3, groups=width)
            self.norm = nn.LayerNorm(width, eps=EPSILON)
            self.mlp = Mlp(width)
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
            self.blocks = nn.Sequential(*(Block(width) for _ in range(DEPTHS[index])))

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


def load_network(checkpoint: Path) -> Any:
    from safetensors.torch import load_file

    network = build_network()
    # strict=True raises on any missing or unexpected weight.
    network.load_state_dict(load_file(checkpoint), strict=True)
    return network.eval()


def validate_export(path: Path) -> None:
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)
    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(INTERFACE):
        raise ValueError(f"Expected the input {INPUT} and the outputs {OUTPUTS}")
    for value in values:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != INTERFACE[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}: {shape}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("The export must be one self-contained ONNX file")


def fold_constants(path: Path) -> None:
    from onnxsim import simplify

    model, valid = simplify(
        onnx.load(path),
        perform_optimization=False,
        overwrite_input_shapes={INPUT: INTERFACE[INPUT]},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded export")
    onnx.save(model, path)


def synthetic(seed: int) -> np.ndarray:
    return np.random.RandomState(seed).standard_normal(INTERFACE[INPUT]).astype(np.float32)
