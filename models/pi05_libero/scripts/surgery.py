"""Rebuild π0.5's vision encoder, LLM and action expert as 4D convolutions and export them for convert.py."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import fold_constants, validate_export

if TYPE_CHECKING:
    from torch import Tensor

IMAGE_SIZE, PATCH_SIZE = 224, 14
IMAGE_TOKENS = (IMAGE_SIZE // PATCH_SIZE) ** 2
# The LLM reads each camera's tokens, then the prompt. π0.5 cuts it at 200 tokens, and the MLA stores the mask's last
# axis in multiples of 16, so the prompt is padded to 208.
CAMERAS, PADDED_PROMPT_TOKENS = 2, 208
PREFIX_TOKENS = CAMERAS * IMAGE_TOKENS + PADDED_PROMPT_TOKENS
ACTION_HORIZON, PADDED_ACTION_SIZE = 50, 32

VISION_LAYERS, LAYERS = 27, 18
VISION_WIDTH, LLM_WIDTH, EXPERT_WIDTH = 1152, 2048, 1024
VISION_HEAD_DIM, HEAD_DIM = 72, 256
# Gemma's query heads that attend at once. With the LLM's 720 queries per head, more than two at a time was no faster.
# With the action expert's 50, all 8 at once ran fastest.
LLM_HEADS_AT_ONCE, EXPERT_HEADS_AT_ONCE = 2, 8
NORM_EPSILON = 1e-6
ROTARY_BASE = 10_000
# Two normalizations per expert layer and one before the output, each with a scale, a shift and a gate.
MODULATIONS, MODULATION_WIDTH = 2 * LAYERS + 1, 3 * EXPERT_WIDTH
# The LLM's layers in each of its parts. All 18 in one program are estimated to take hours to compile.
LLM_PARTS = (range(0, 4), range(4, 8), range(8, 12), range(12, 16), range(16, 18))
# Added to the attention scores of padding tokens.
MASK_VALUE = -16_384.0

# Shapes are [1, channels, height, tokens]. Neat's are channels last: [1, height, tokens, channels].
IMAGE_TOKENS_SHAPE = [1, LLM_WIDTH, 1, IMAGE_TOKENS]
HIDDEN_SHAPE = [1, LLM_WIDTH, 1, PREFIX_TOKENS]
# 1 for each padding token and 0 for the others.
PADDING_SHAPE = [1, PREFIX_TOKENS, 1, 1]
# Each LLM layer's keys, then its values. The action expert would have to slice larger tensors, which takes longer.
# Neat takes at most 16 separate buffers per run. These tensors share one, because one LLM run writes them all.
PREFIX_STATES = {f"prefix_states_{layer}": [1, HEAD_DIM, 2, PREFIX_TOKENS] for layer in range(LAYERS)}
# Each component's inputs, in the order its first ELF reads them, and its outputs.
INPUTS = {
    "vision": {"frame": [1, 3, IMAGE_SIZE, IMAGE_SIZE]},
    "llm": {
        **{f"image_tokens_{camera}": IMAGE_TOKENS_SHAPE for camera in range(CAMERAS)},
        "prompt_embeddings": [1, LLM_WIDTH, 1, PADDED_PROMPT_TOKENS],
        "prefix_padding": PADDING_SHAPE,
    },
    "action_expert": {
        "noisy_actions": [1, PADDED_ACTION_SIZE, 1, ACTION_HORIZON],
        "time_modulation": [1, MODULATION_WIDTH, 1, MODULATIONS],
        "action_rotary": [1, HEAD_DIM, 1, ACTION_HORIZON],
        "prefix_states_0": PREFIX_STATES["prefix_states_0"],
        "prefix_padding": PADDING_SHAPE,
        **PREFIX_STATES,
    },
}
OUTPUTS = {
    "vision": {"image_tokens": IMAGE_TOKENS_SHAPE},
    "llm": PREFIX_STATES,
    "action_expert": {"velocity": [1, PADDED_ACTION_SIZE, 1, ACTION_HORIZON]},
}
COMPONENTS = tuple(INPUTS)

PALIGEMMA = "model.paligemma_with_expert.paligemma.model."
VISION = PALIGEMMA + "vision_tower.vision_model."
PROJECTOR = PALIGEMMA + "multi_modal_projector."
LLM = PALIGEMMA + "language_model."
EXPERT = "model.paligemma_with_expert.gemma_expert.model."
# The settings of config.json that the rewrite relies on.
CONFIG = {
    "type": "pi05",
    "chunk_size": ACTION_HORIZON,
    "max_action_dim": PADDED_ACTION_SIZE,
    "paligemma_variant": "gemma_2b",
    "action_expert_variant": "gemma_300m",
    "image_resolution": [IMAGE_SIZE, IMAGE_SIZE],
    "tokenizer_max_length": 200,
}


def prepare_model(source: Path, output_dir: Path) -> list[Path]:
    """Export each part of the original checkpoint, in the order the package runs them."""
    weights = load_weights(source)
    networks = {"vision": vision, "action_expert": action_expert}
    networks |= {llm_part_name(layers): llm_part(layers) for layers in LLM_PARTS}
    graphs = []
    for component in COMPONENTS:
        for name, (inputs, outputs) in parts(component).items():
            graphs.append(output_dir / f"{name}.onnx")
            export_network(networks[name], weights, inputs, outputs, graphs[-1])
    return graphs


def load_weights(source: Path) -> dict[str, Tensor]:
    """The checkpoint in float32 without its two output layers, after checking the settings the rewrite relies on."""
    from safetensors.torch import load_file

    config = json.loads((source.parent / "config.json").read_text(encoding="utf-8"))
    differing = {name: config.get(name) for name, value in CONFIG.items() if config.get(name) != value}
    if differing:
        raise ValueError(f"Unsupported π0.5 checkpoint: config.json has {differing}")
    return {name: value.float() for name, value in load_file(source).items() if "lm_head" not in name}


def parts(component: str) -> dict[str, tuple[dict, dict]]:
    """The inputs and outputs of each graph that compile.py joins into the component's MPK, in run order."""
    if component != "llm":
        return {component: (INPUTS[component], OUTPUTS[component])}

    interfaces, earlier = {}, {}
    # Neat hands the package's inputs to the first part only, so that part returns the mask for the others.
    mask = {"prefix_mask": PADDING_SHAPE}
    for layers in LLM_PARTS:
        inputs = {f"hidden_{layers.start}": HIDDEN_SHAPE, **mask}
        states = {f"states_{layers.start}": [1, HEAD_DIM, 2 * len(layers), PREFIX_TOKENS]}
        outputs = {f"hidden_{layers.stop}": HIDDEN_SHAPE, **states}
        if layers.start == 0:
            inputs, outputs = INPUTS["llm"], {**outputs, **mask}
        if layers.stop == LAYERS:
            # Neat returns only what the last part writes, so that part passes on the keys and values of them all.
            inputs, outputs = {**inputs, **earlier}, OUTPUTS["llm"]
        interfaces[llm_part_name(layers)] = inputs, outputs
        earlier |= states
    return interfaces


def llm_part_name(layers: range) -> str:
    return f"llm_{layers.start}"


def export_network(
    network: Callable[..., Any], weights: dict[str, Tensor], inputs: dict, outputs: dict, path: Path
) -> None:
    import torch

    class Network(torch.nn.Module):
        def forward(self, *tensors: Tensor) -> Any:
            return network(weights, *tensors)

    with torch.inference_mode():
        torch.onnx.export(
            Network().eval(),
            tuple(torch.zeros(shape) for shape in inputs.values()),
            str(path),
            input_names=list(inputs),
            output_names=list(outputs),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    fold_constants(path)
    validate_export(path, inputs, outputs, forbidden_ops=("Shape", "Constant", "Expand"))
    store_bf16_weights(path)


def store_bf16_weights(path: Path) -> None:
    """Halve the file without changing a value, because the registry takes at most 5 GiB per conversion.

    The checkpoint's weights are BF16, so the lower 16 bits of their FP32 values are zero. compile.py restores the file.
    """
    model = onnx.load(path)
    casts = []
    for tensor in model.graph.initializer:
        if tensor.data_type != onnx.TensorProto.FLOAT:
            continue
        bits = np.frombuffer(tensor.raw_data, np.uint32)
        if bits.size < 1024 or (bits & 0xFFFF).any():
            continue
        name = tensor.name
        tensor.name = f"{name}_bf16"
        tensor.data_type = onnx.TensorProto.BFLOAT16
        tensor.raw_data = (bits >> 16).astype(np.uint16).tobytes()
        casts.append(onnx.helper.make_node("Cast", [tensor.name], [name], to=onnx.TensorProto.FLOAT))
    nodes = [*casts, *model.graph.node]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.save(model, path)


# Each network below works on [1, channels, 1, tokens], so every projection is a 1 x 1 convolution.


def vision(weights: dict[str, Tensor], frame: Tensor) -> Tensor:
    """SigLIP's encoder and PaliGemma's projector."""
    from torch.nn import functional as F

    embeddings, projector = Layer(weights, VISION + "embeddings."), Layer(weights, PROJECTOR)
    patches = F.conv2d(
        frame, embeddings["patch_embedding.weight"], embeddings["patch_embedding.bias"], stride=PATCH_SIZE
    )
    hidden = patches.reshape(1, VISION_WIDTH, 1, IMAGE_TOKENS)
    hidden = hidden + embeddings["position_embedding.weight"].T[None, :, None]

    for index in range(VISION_LAYERS):
        layer = Layer(weights, f"{VISION}encoder.layers.{index}.")
        query, key, value = layer.query_key_value(layer_norm(layer, "layer_norm1", hidden), VISION_HEAD_DIM, bias=True)
        hidden = hidden + layer.project_vision_heads("self_attn.out_proj", attention(query, key, value))
        widened = layer.linear("mlp.fc1", layer_norm(layer, "layer_norm2", hidden), bias=True)
        hidden = hidden + layer.linear("mlp.fc2", tanh_gelu(widened), bias=True)
    return projector.linear("linear", layer_norm(Layer(weights, VISION), "post_layernorm", hidden), bias=True)


def llm_part(layers: range) -> Callable[..., tuple[Tensor, ...]]:
    """Some of Gemma's 18 layers. The action expert reads each layer's keys and values, and nothing reads the text."""

    def network(weights: dict[str, Tensor], *inputs: Tensor) -> tuple[Tensor, ...]:
        import torch

        if layers.start == 0:
            *embeddings, prefix_padding = inputs
            hidden, prefix_mask, states = torch.cat(embeddings, dim=3), prefix_padding * MASK_VALUE, []
        else:
            hidden, prefix_mask, *states = inputs

        # The used tokens come first, without gaps, so their positions are constants.
        rotary = rotary_embedding(torch.arange(PREFIX_TOKENS))
        for index in layers:
            layer = Layer(weights, f"{LLM}layers.{index}.")
            query, key, value = layer.query_key_value(rms_norm(hidden, layer.scale("input_layernorm")), HEAD_DIM)
            key = rotate(key, rotary)
            states += [key, value]
            if index < LAYERS - 1:
                attended = shared_head_attention(rotate(query, rotary), key, value, prefix_mask, LLM_HEADS_AT_ONCE)
                hidden = hidden + layer.linear("self_attn.o_proj", attended)
                hidden = hidden + gated_mlp(layer, rms_norm(hidden, layer.scale("post_attention_layernorm")))
        joined = torch.cat(states, dim=2)
        if layers.stop == LAYERS:
            # Splitting the earlier parts' states before joining them would compile to a separate ELF for each layer.
            return joined.split(2, dim=2)
        return (hidden, joined, prefix_mask) if layers.start == 0 else (hidden, joined)

    return network


def action_expert(
    weights: dict[str, Tensor],
    noisy_actions: Tensor,
    time_modulation: Tensor,
    action_rotary: Tensor,
    first_states: Tensor,
    prefix_padding: Tensor,
    *later_states: Tensor,
) -> Tensor:
    """One denoising step. Every action attends to the prefix and to all actions."""
    import torch

    policy = Layer(weights, "model.")
    modulations = [row.split(EXPERT_WIDTH, dim=1) for row in time_modulation.split(1, dim=3)]
    # The scales of these normalizations come from time_modulation.
    unscaled = torch.ones(1, EXPERT_WIDTH, 1, 1)
    mask = torch.cat([prefix_padding * MASK_VALUE, torch.zeros(1, ACTION_HORIZON, 1, 1)], dim=1)

    hidden = policy.linear("action_in_proj", noisy_actions, bias=True)
    for index, layer_states in enumerate((first_states, *later_states)):
        prefix_key, prefix_value = layer_states.split(1, dim=2)
        layer = Layer(weights, f"{EXPERT}layers.{index}.")
        scale, shift, gate = modulations[2 * index]
        query, key, value = layer.query_key_value(rms_norm(hidden, unscaled) * scale + shift, HEAD_DIM)
        key = torch.cat([prefix_key, rotate(key, action_rotary)], dim=3)
        value = torch.cat([prefix_value, value], dim=3)
        attended = shared_head_attention(rotate(query, action_rotary), key, value, mask, EXPERT_HEADS_AT_ONCE)
        hidden = hidden + layer.linear("self_attn.o_proj", attended) * gate

        scale, shift, gate = modulations[2 * index + 1]
        hidden = hidden + gated_mlp(layer, rms_norm(hidden, unscaled) * scale + shift) * gate
    scale, shift, _ = modulations[-1]
    return policy.linear("action_out_proj", rms_norm(hidden, unscaled) * scale + shift, bias=True)


class Layer:
    """The weights of one transformer layer."""

    def __init__(self, weights: dict[str, Tensor], prefix: str) -> None:
        self.weights, self.prefix = weights, prefix

    def __getitem__(self, name: str) -> Tensor:
        return self.weights[self.prefix + name]

    def linear(self, name: str, hidden: Tensor, *, bias: bool = False) -> Tensor:
        from torch.nn import functional as F

        return F.conv2d(hidden, self[name + ".weight"][:, :, None, None], self[name + ".bias"] if bias else None)

    def scale(self, name: str) -> Tensor:
        """Gemma stores each normalization's scale minus one."""
        return 1 + self[name + ".weight"][None, :, None, None]

    def query_key_value(self, hidden: Tensor, head_dim: int, *, bias: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        """Each projection as [1, padded head_dim, heads, tokens]. The query's weights hold the division by its root."""
        import torch
        from torch.nn import functional as F

        projections = []
        for name, scale in (("q", head_dim**-0.5), ("k", 1.0), ("v", 1.0)):
            weight = pad_heads(self[f"self_attn.{name}_proj.weight"] * scale, head_dim)
            offset = pad_heads(self[f"self_attn.{name}_proj.bias"] * scale, head_dim) if bias else None
            heads = F.conv2d(hidden, weight[:, :, None, None], offset)
            projections.append(torch.cat(heads.split(padded(head_dim), dim=1), dim=2))
        return projections[0], projections[1], projections[2]

    def project_vision_heads(self, name: str, heads: Tensor) -> Tensor:
        """Project [1, padded head_dim, heads, tokens] in one convolution, without joining the heads first."""
        from torch.nn import functional as F

        weight = pad_heads(self[name + ".weight"].T, VISION_HEAD_DIM).T
        weight = weight.unflatten(1, (-1, padded(VISION_HEAD_DIM))).transpose(1, 2)
        return F.conv2d(heads, weight[..., None], self[name + ".bias"])


def padded(head_dim: int) -> int:
    """The next multiple of 16, where the MLA splits, multiplies and joins heads much faster."""
    return math.ceil(head_dim / 16) * 16


def pad_heads(rows: Tensor, head_dim: int) -> Tensor:
    """Add zero rows to each head's weights or biases. They change no score and no output."""
    from torch.nn import functional as F

    heads = rows.unflatten(0, (-1, head_dim))
    # F.pad takes the last axis first.
    return F.pad(heads, (0, 0) * (heads.ndim - 2) + (0, padded(head_dim) - head_dim)).flatten(0, 1)


def attention(query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None = None) -> Tensor:
    """Attention with its softmax over the channel axis."""
    import torch

    # n batch, h head, w query token. Scores: c channel, q key token. Attended: c key token, q value channel.
    scores = torch.einsum("nchw,nchq->nqhw", query, key)
    if mask is not None:
        scores = scores + mask
    return torch.einsum("nchw,nqhc->nqhw", scores.softmax(dim=1), value)


def shared_head_attention(query: Tensor, key: Tensor, value: Tensor, mask: Tensor, heads_at_once: int) -> Tensor:
    """Gemma's one key and value head serves every query head. Heads that run at once join on the token axis."""
    import torch

    outputs = []
    for heads in query.split(heads_at_once, dim=2):
        attended = attention(torch.cat(heads.split(1, dim=2), dim=3), key, value, mask)
        outputs += attended.split(query.shape[3], dim=3)
    return torch.cat(outputs, dim=1)


def rotary_embedding(positions: Tensor) -> Tensor:
    """[1, HEAD_DIM, 1, positions]: the cosines, then the sines."""
    import torch

    frequencies = ROTARY_BASE ** (-torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM)
    angles = frequencies[:, None] * positions
    return torch.cat([angles.cos(), angles.sin()]).float()[None, :, None]


def rotate(heads: Tensor, rotary: Tensor) -> Tensor:
    import torch

    (first, second), (cosine, sine) = heads.split(HEAD_DIM // 2, dim=1), rotary.split(HEAD_DIM // 2, dim=1)
    return torch.cat([first * cosine - second * sine, second * cosine + first * sine], dim=1)


def rms_norm(hidden: Tensor, scale: Tensor) -> Tensor:
    """In the one form the compiler recognizes as RMSNorm, which needs a constant scale for each channel."""
    import torch

    return hidden / torch.sqrt((hidden * hidden).mean(1, keepdim=True) + NORM_EPSILON) * scale


def layer_norm(layer: Layer, name: str, hidden: Tensor) -> Tensor:
    from torch.nn import functional as F

    scale, shift = layer[name + ".weight"], layer[name + ".bias"]
    return F.layer_norm(hidden.permute(0, 2, 3, 1), scale.shape, scale, shift, NORM_EPSILON).permute(0, 3, 1, 2)


def gated_mlp(layer: Layer, hidden: Tensor) -> Tensor:
    gate = tanh_gelu(layer.linear("mlp.gate_proj", hidden))
    return layer.linear("mlp.down_proj", gate * layer.linear("mlp.up_proj", hidden))


def tanh_gelu(hidden: Tensor) -> Tensor:
    """The checkpoint's tanh GELU, exactly, written with the sigmoid the MLA runs."""
    scale = 2 * math.sqrt(2 / math.pi)
    return hidden * (hidden * (hidden * hidden * (0.044715 * scale) + scale)).sigmoid()
