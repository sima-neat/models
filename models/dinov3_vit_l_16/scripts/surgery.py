"""Rebuild DINOv3 ViT-L/16 as 4D convolutions with folded scales and tanh-form GELUs and export ONNX for convert.py."""

import math

from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import fold_constants, synthetic_input, validate_export
from utils import surgery_helpers as graph

IMAGE_SIZE = 224
PATCH_SIZE = 16
PATCHES = (IMAGE_SIZE // PATCH_SIZE) ** 2
HIDDEN_SIZE = 1024
HEADS = 16
HEAD_SIZE = HIDDEN_SIZE // HEADS
MLP_SIZE = 4 * HIDDEN_SIZE
DEPTH = 24
REGISTERS = 4
PREFIX = 1 + REGISTERS
EPSILON = 1e-5
# The load_weights entry with timm's rotary embedding of the 14x14 grid: [196, 128], sines then cosines.
ROTARY_EMBEDDING = "rope.embedding"
# The temperature of timm's DINOv3 rotary embedding, as every timm vit_*_dinov3 model sets it.
ROTARY_TEMPERATURE = 100
INPUTS = {"pixel_values": [1, 3, IMAGE_SIZE, IMAGE_SIZE]}
OUTPUTS = {"class_embedding": [1, HIDDEN_SIZE], "patch_embeddings": [1, PATCHES, HIDDEN_SIZE]}
INTERFACE = {**INPUTS, **OUTPUTS}
# The seed of the input torch traces the export with.
EXPORT_SEED = 123
# GELU runs in its tanh form, x * sigmoid(GELU_SCALE (x + GELU_CUBIC x^3)): the compiler's BF16 erf keeps the
# w16a16 class embedding at cosine 0.9932 with timm's DINOv3, the tanh form at 0.9998. It is written
# x * sigmoid(x * (a + b * x * x)): with the operands ordered x * sigmoid(x * (x * x * b + a)) it quantizes to one
# operation fewer, a fused multiply-add, but the ViT-S/16 MLA stage measured 20 us slower.
GELU_SCALE = 2 * math.sqrt(2 / math.pi)
GELU_CUBIC = 0.044715


def prepare_model(source, output_dir):
    import torch

    output = output_dir / "model.onnx"
    torch.set_num_threads(4)
    encoder = build_encoder(load_weights(source))
    with torch.inference_mode():
        torch.onnx.export(
            encoder,
            (torch.from_numpy(synthetic_input(EXPORT_SEED, INPUTS["pixel_values"])),),
            str(output),
            input_names=list(INPUTS),
            output_names=list(OUTPUTS),
            opset_version=onnx_opset_version(),
            do_constant_folding=True,
            dynamo=False,
        )
    fold_constants(output)
    validate_export(output, INPUTS, OUTPUTS, forbidden_ops=("Shape", "Size", "If", "Loop"))
    return output


def load_weights(checkpoint):
    """timm's state dict from the official checkpoint, with the rotary embedding as its own entry, in float64."""
    import torch
    from safetensors.torch import load_file

    weights = {**load_file(checkpoint), ROTARY_EMBEDDING: rotary_embedding()}
    expected = graph.weight_shapes(
        hidden_size=HIDDEN_SIZE,
        mlp_size=MLP_SIZE,
        depth=DEPTH,
        patch_size=PATCH_SIZE,
        patches=PATCHES,
        registers=REGISTERS,
        head_size=HEAD_SIZE,
        rotary_embedding=ROTARY_EMBEDDING,
    )
    differing = sorted(
        name for name in {*weights, *expected} if name not in weights or list(weights[name].shape) != expected.get(name)
    )
    if differing:
        raise ValueError(f"the checkpoint is not timm's DINOv3 ViT-L/16; it differs at {differing[:4]}")
    return {name: value.to(torch.float64) for name, value in weights.items()}


def rotary_embedding():
    """timm's DINOv3 rotary embedding of the 14x14 patch grid of a 224x224 image, which timm computes from the input
    shape and keeps in no checkpoint: [196, 2 * HEAD_SIZE], sines then cosines."""
    import torch
    from timm.layers.pos_embed_sincos import RotaryEmbeddingDinoV3

    grid = IMAGE_SIZE // PATCH_SIZE
    rotary = RotaryEmbeddingDinoV3(HEAD_SIZE, temperature=ROTARY_TEMPERATURE, feat_shape=[grid, grid])
    with torch.inference_mode():
        return rotary.get_embed()


def build_encoder(weights):
    """DINOv3 ViT-L/16 with every layer as a 4D, batch-one operation on [1, C, 1, tokens] tensors."""
    import torch
    from torch import nn

    def conv(weight, bias=None):
        layer = nn.Conv2d(weight.shape[1], weight.shape[0], 1, bias=bias is not None)
        layer.weight.data = weight[:, :, None, None].float().clone()
        if bias is not None:
            layer.bias.data = bias.float().clone()
        return layer

    class Norm(nn.Module):
        # Keep each LayerNorm's scale and shift here instead of folding into the next INT8 conv
        # (folding dropped ViT-S/16 w8a16 cosine from 0.997 to 0.976).

        def __init__(self, prefix):
            super().__init__()
            self.register_buffer("scale", weights[f"{prefix}.weight"].float().clone())
            self.register_buffer("shift", weights[f"{prefix}.bias"].float().clone())

        def forward(self, hidden):
            channels_last = hidden.permute(0, 2, 3, 1)
            normalized = nn.functional.layer_norm(channels_last, (HIDDEN_SIZE,), self.scale, self.shift, EPSILON)
            return normalized.permute(0, 3, 1, 2)

    def split_heads(tensor):
        # [1, heads * 64, 1, T] -> [1, 64, heads, T], where channel h * 64 + d is head h, as timm splits heads.
        return torch.cat(torch.split(tensor, HEAD_SIZE, dim=1), dim=2)

    sines, cosines = weights[ROTARY_EMBEDDING].T.tensor_split(2)

    class Block(nn.Module):
        def __init__(self, index):
            super().__init__()
            weight = {
                name.removeprefix(f"blocks.{index}."): value
                for name, value in weights.items()
                if name.startswith(f"blocks.{index}.")
            }
            query, key, value = weight["attn.qkv.weight"].chunk(3)
            query = query * HEAD_SIZE**-0.5
            self.norm1, self.norm2 = Norm(f"blocks.{index}.norm1"), Norm(f"blocks.{index}.norm2")
            self.query, self.key, self.value = conv(query), conv(key), conv(value)
            tokens = PREFIX + PATCHES
            cosine, sine = torch.ones(1, HEAD_SIZE, 1, tokens), torch.zeros(1, HEAD_SIZE, 1, tokens)
            cosine[0, :, 0, PREFIX:], sine[0, :, 0, PREFIX:] = cosines, sines
            self.register_buffer("cosine", cosine)
            self.register_buffer("sine", sine)
            # LayerScale gamma * (W x + b) folds into the convolution before it.
            layer_scale = weight["gamma_1"][:, None]
            self.output = conv(weight["attn.proj.weight"] * layer_scale, weight["attn.proj.bias"] * layer_scale[:, 0])
            self.fc1 = conv(weight["mlp.fc1.weight"], weight["mlp.fc1.bias"])
            layer_scale = weight["gamma_2"][:, None]
            self.fc2 = conv(weight["mlp.fc2.weight"] * layer_scale, weight["mlp.fc2.bias"] * layer_scale[:, 0])

        def attention(self, hidden):
            query, key, value = (split_heads(projection(hidden)) for projection in (self.query, self.key, self.value))
            query = query * self.cosine + rotate_half(query) * self.sine
            key = key * self.cosine + rotate_half(key) * self.sine
            # n batch, h head, w query token. Scores: c channel, q key token. Context: c key token, q value channel.
            probabilities = torch.softmax(torch.einsum("nchw,nchq->nqhw", query, key), dim=1)
            context = torch.einsum("nchw,nqhc->nqhw", probabilities, value)
            return self.output(torch.cat(torch.split(context, 1, dim=2), dim=1))

        def forward(self, hidden):
            hidden = hidden + self.attention(self.norm1(hidden))
            mlp = self.fc1(self.norm2(hidden))
            return hidden + self.fc2(mlp * torch.sigmoid(mlp * (GELU_SCALE + GELU_SCALE * GELU_CUBIC * mlp * mlp)))

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.patches = nn.Conv2d(3, HIDDEN_SIZE, PATCH_SIZE, PATCH_SIZE)
            self.patches.weight.data = weights["patch_embed.proj.weight"].float().clone()
            self.patches.bias.data = weights["patch_embed.proj.bias"].float().clone()
            prefix = torch.cat([weights["cls_token"], weights["reg_token"]], dim=1)
            self.register_buffer("prefix", prefix.permute(0, 2, 1)[:, :, None].float().clone())
            self.blocks = nn.ModuleList(Block(index) for index in range(DEPTH))
            self.norm = Norm("norm")

        def forward(self, pixel_values):
            hidden = torch.cat([self.prefix, self.patches(pixel_values).reshape(1, HIDDEN_SIZE, 1, PATCHES)], dim=3)
            for block in self.blocks:
                hidden = block(hidden)
            hidden = self.norm(hidden)
            return (
                hidden[..., 0].reshape(1, HIDDEN_SIZE),
                hidden[..., PREFIX:].reshape(1, HIDDEN_SIZE, PATCHES).transpose(1, 2),
            )

    return Encoder().eval()


def rotate_half(heads):
    """Return timm's rotate_half, [-x2, x1], along axis 1 of [1, HEAD_SIZE, heads, T]."""
    import torch

    half = HEAD_SIZE // 2
    return torch.cat([-heads[:, half:], heads[:, :half]], dim=1)
