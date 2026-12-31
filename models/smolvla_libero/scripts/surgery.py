"""Rebuild SmolVLA's vision encoder, LLM and action expert as 4D convolutions and export them for convert.py."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import fold_constants, validate_export

if TYPE_CHECKING:
    from torch import Tensor

IMAGE_SIZE, PATCH_SIZE = 512, 16
PATCHES = (IMAGE_SIZE // PATCH_SIZE) ** 2
# Groups of 256 patches read all 1,024 in turn, which takes 9% fewer cycles than one attention for all.
PATCHES_PER_ATTENTION = 256
# The connector joins 4 x 4 patches into one image token.
PIXEL_SHUFFLE = 4
IMAGE_TOKENS = PATCHES // PIXEL_SHUFFLE**2
CAMERAS, INSTRUCTION_TOKENS = 2, 48
# The LLM reads each camera's tokens, then the padded instruction, then one token for the robot state.
PREFIX_TOKENS = CAMERAS * IMAGE_TOKENS + INSTRUCTION_TOKENS + 1
# The mask is padded, because the MLA stores the last axis in multiples of 16.
PADDED_PREFIX_TOKENS = 192
ACTION_HORIZON, PADDED_VALUES = 50, 32

VISION_LAYERS, LAYERS = 12, 16
VISION_WIDTH, LLM_WIDTH, EXPERT_WIDTH = 768, 960, 720
HEAD_DIM, KEY_VALUE_HEADS = 64, 5
# In the LLM and the action expert, this many query heads share each key and value head.
QUERIES_PER_KEY = 3
LAYER_NORM_EPSILON, RMS_NORM_EPSILON = 1e-6, 1e-5
ROTARY_BASE = 10_000
# Added to the attention scores of tokens a query must not read. BF16 rounds float32's minimum to minus infinity.
MASK_VALUE = -10_000.0

IMAGE_TOKENS_SHAPE = [1, IMAGE_TOKENS, LLM_WIDTH]
# The prefix's keys and values of two layers, a row per head: keys, values, keys, values. The package takes and returns
# them as [1, rows, tokens, HEAD_DIM]. In every step, the action expert copies each layer out of a larger tensor, and
# Neat spends time on each tensor. A request takes 140 ms with two layers per tensor, 146 ms with 32 separate tensors,
# and 148 ms with one tensor for all keys and one for all values.
LAYERS_PER_TENSOR = 2
KEY_VALUE_TENSORS = LAYERS // LAYERS_PER_TENSOR
KEY_VALUE_SHAPE = [1, HEAD_DIM, 2 * LAYERS_PER_TENSOR * KEY_VALUE_HEADS, PREFIX_TOKENS]
MASK_SHAPE = [1, 1, PADDED_PREFIX_TOKENS]
# Each component's graph inputs and outputs. The inputs are in the order the compiled program reads them, because
# inference.py hands them to the MLA by position.
INPUTS = {
    "vision": {"frame": [1, 3, IMAGE_SIZE, IMAGE_SIZE]},
    "llm": {
        **{f"image_tokens_{camera}": IMAGE_TOKENS_SHAPE for camera in range(CAMERAS)},
        "instruction_embeddings": [1, INSTRUCTION_TOKENS, LLM_WIDTH],
        "state": [1, 1, PADDED_VALUES],
        "prefix_rotary": [1, PREFIX_TOKENS, HEAD_DIM],
        "prefix_mask": MASK_SHAPE,
    },
    "action_expert": {
        "noisy_actions": [1, ACTION_HORIZON, PADDED_VALUES],
        "time_embedding": [1, 1, EXPERT_WIDTH],
        "action_rotary": [1, ACTION_HORIZON, HEAD_DIM],
        "prefix_key_values_0": KEY_VALUE_SHAPE,
        "prefix_mask": MASK_SHAPE,
        **{f"prefix_key_values_{index}": KEY_VALUE_SHAPE for index in range(1, KEY_VALUE_TENSORS)},
    },
}
OUTPUTS = {
    "vision": {"image_tokens": IMAGE_TOKENS_SHAPE},
    "llm": {f"prefix_key_values_{index}": KEY_VALUE_SHAPE for index in range(KEY_VALUE_TENSORS)},
    "action_expert": {"velocity": [1, ACTION_HORIZON, PADDED_VALUES]},
}
COMPONENTS = tuple(INPUTS)

VISION = "model.vlm_with_expert.vlm.model.vision_model."
CONNECTOR = "model.vlm_with_expert.vlm.model.connector.modality_projection.proj.weight"
LLM = "model.vlm_with_expert.vlm.model.text_model."
EXPERT = "model.vlm_with_expert.lm_expert."
# The settings of config.json that the rewrite relies on.
CONFIG = {
    "type": "smolvla",
    "chunk_size": ACTION_HORIZON,
    "max_state_dim": PADDED_VALUES,
    "max_action_dim": PADDED_VALUES,
    "resize_imgs_with_padding": [IMAGE_SIZE, IMAGE_SIZE],
    "tokenizer_max_length": INSTRUCTION_TOKENS,
    "add_image_special_tokens": False,
    "attention_mode": "cross_attn",
    "prefix_length": 0,
    "num_vlm_layers": LAYERS,
    "num_expert_layers": 0,
    "self_attn_every_n_layers": 2,
    "expert_width_multiplier": EXPERT_WIDTH / LLM_WIDTH,
}


def prepare_model(source: Path, output_dir: Path) -> list[Path]:
    """Export each component of the original checkpoint, in COMPONENTS order."""
    import torch

    torch.set_num_threads(4)
    weights = load_weights(source)
    networks = {"vision": vision, "llm": llm, "action_expert": action_expert}
    graphs = []
    for component, network in networks.items():
        graphs.append(output_dir / f"{component}.onnx")
        export_network(network, weights, INPUTS[component], OUTPUTS[component], graphs[-1])
    return graphs


def load_weights(source: Path) -> dict[str, Tensor]:
    """The checkpoint in float32, after checking the settings the rewrite relies on."""
    from safetensors.torch import load_file

    config = json.loads((source.parent / "config.json").read_text(encoding="utf-8"))
    differing = {name: config.get(name) for name, value in CONFIG.items() if config.get(name) != value}
    if differing:
        raise ValueError(f"Unsupported SmolVLA checkpoint: config.json has {differing}")
    return {name: value.float() for name, value in load_file(source).items()}


def export_network(network: Callable[..., Any], weights: dict[str, Tensor], inputs: dict, outputs: dict, path: Path):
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


# Each network below works on [1, channels, 1, tokens], so every
# projection is a 1 x 1 convolution and the MLA needs no transpose.


def vision(weights: dict[str, Tensor], frame: Tensor) -> Tensor:
    """SigLIP's encoder and the connector, scaled as the LLM reads its tokens."""
    import torch
    from torch.nn import functional as F

    embeddings = VISION + "embeddings."
    hidden = F.conv2d(
        frame,
        weights[embeddings + "patch_embedding.weight"],
        weights[embeddings + "patch_embedding.bias"],
        stride=PATCH_SIZE,
    ).reshape(1, VISION_WIDTH, 1, PATCHES)
    hidden = hidden + channels_first(weights[embeddings + "position_embedding.weight"][None])

    for index in range(VISION_LAYERS):
        layer = Layer(weights, f"{VISION}encoder.layers.{index}.")
        query, key, value = layer.query_key_value(layer_norm(layer, "layer_norm1", hidden))
        attended = [attention(queries, key, value) for queries in query.split(PATCHES_PER_ATTENTION, dim=3)]
        hidden = hidden + layer.output("self_attn.out_proj", torch.cat(attended, dim=3))
        widened = layer.linear("mlp.fc1", layer_norm(layer, "layer_norm2", hidden))
        hidden = hidden + layer.linear("mlp.fc2", tanh_gelu(widened))
    hidden = layer_norm(Layer(weights, VISION), "post_layernorm", hidden)

    # The connector stacks 4 x 4 patches, row by row, into one vector for its linear layer. That is a convolution.
    side = IMAGE_SIZE // PATCH_SIZE
    projection = weights[CONNECTOR].reshape(LLM_WIDTH, PIXEL_SHUFFLE, PIXEL_SHUFFLE, VISION_WIDTH).permute(0, 3, 1, 2)
    grid = hidden.reshape(1, VISION_WIDTH, side, side)
    tokens = F.conv2d(grid, projection * math.sqrt(LLM_WIDTH), stride=PIXEL_SHUFFLE)
    return tokens.reshape(1, LLM_WIDTH, IMAGE_TOKENS).transpose(1, 2)


def llm(weights: dict[str, Tensor], *inputs: Tensor) -> tuple[Tensor, ...]:
    """The first 16 layers of SmolLM2, returning what the action expert reads: every layer's keys and values.

    The expert's cross-attention layers project the prefix keys and values once more. The result is the same in every
    denoising step, so it is computed here.
    """
    import torch

    *tokens, state, prefix_rotary, prefix_mask = inputs
    state = linear(channels_first(state), weights["model.state_proj.weight"], weights["model.state_proj.bias"])
    hidden = torch.cat([*map(channels_first, tokens), state], dim=3)
    rotary = channels_first(prefix_rotary)
    query_rotary = torch.cat([rotary] * QUERIES_PER_KEY, dim=3)
    # Only the state token, which is the last one, reads the state token.
    state_mask = torch.zeros(1, PREFIX_TOKENS, 1, PREFIX_TOKENS)
    state_mask[:, -1, :, :-1] = MASK_VALUE
    mask = key_mask(prefix_mask) + state_mask.repeat(1, 1, 1, QUERIES_PER_KEY)

    key_values = []
    for index in range(LAYERS):
        layer, expert = Layer(weights, f"{LLM}layers.{index}."), Layer(weights, f"{EXPERT}layers.{index}.")
        query, key, value = layer.query_key_value(rms_norm(layer, "input_layernorm", hidden))
        key = rotate(key, rotary)
        if is_cross_attention(index):
            key_values.append(split_heads(expert.linear("self_attn.k_proj", merge_heads(key))))
            key_values.append(split_heads(expert.linear("self_attn.v_proj", merge_heads(value))))
        else:
            key_values += [key, value]
        if index < LAYERS - 1:
            attended = attention(rotate(query, query_rotary), key, value, mask)
            hidden = hidden + layer.output("self_attn.o_proj", attended)
            hidden = hidden + gated_mlp(layer, rms_norm(layer, "post_attention_layernorm", hidden))
    per_tensor = 2 * LAYERS_PER_TENSOR
    return tuple(torch.cat(key_values[i : i + per_tensor], dim=2) for i in range(0, len(key_values), per_tensor))


def action_expert(weights: dict[str, Tensor], *inputs: Tensor) -> Tensor:
    """One denoising step. Even layers attend to the prefix and earlier actions, odd layers to the prefix alone."""
    import torch
    from torch.nn import functional as F

    noisy_actions, time_embedding, action_rotary, first_layers, prefix_mask, *other_layers = inputs
    # LeRobot joins the projected actions and the time embedding, then applies one linear layer to both. Applying each
    # half of its weight to its own input gives the same sum and needs no copy of the time for every action.
    action_weight, time_weight = weights["model.action_time_mlp_in.weight"].split(EXPERT_WIDTH, dim=1)
    action_bias = weights["model.action_time_mlp_in.bias"] + action_weight @ weights["model.action_in_proj.bias"]
    hidden = linear(
        channels_first(noisy_actions), action_weight @ weights["model.action_in_proj.weight"], action_bias
    ) + linear(channels_first(time_embedding), time_weight)
    hidden = linear(
        F.silu(hidden), weights["model.action_time_mlp_out.weight"], weights["model.action_time_mlp_out.bias"]
    )

    rotary = channels_first(action_rotary)
    query_rotary = torch.cat([rotary] * QUERIES_PER_KEY, dim=3)
    # LeRobot counts the actions from 0 in the layers that read only the prefix.
    cross_rotary = channels_first(rotary_embedding(torch.arange(ACTION_HORIZON).repeat(QUERIES_PER_KEY)))
    cross_mask = key_mask(prefix_mask)
    later_actions = torch.full((ACTION_HORIZON, ACTION_HORIZON), MASK_VALUE).tril(-1)
    later_actions = F.pad(later_actions, (0, 0, PREFIX_TOKENS, 0)).reshape(1, -1, 1, ACTION_HORIZON)
    joint_mask = torch.cat([cross_mask, torch.zeros(1, ACTION_HORIZON, 1, 1)], dim=1)
    joint_mask = joint_mask + later_actions.repeat(1, 1, 1, QUERIES_PER_KEY)

    key_values = [part for layers in (first_layers, *other_layers) for part in layers.split(KEY_VALUE_HEADS, dim=2)]
    for index, (key, value) in enumerate(zip(key_values[::2], key_values[1::2], strict=True)):
        layer = Layer(weights, f"{EXPERT}layers.{index}.")
        normalized = rms_norm(layer, "input_layernorm", hidden)
        if is_cross_attention(index):
            query = rotate(layer.query(normalized), cross_rotary)
            attended = attention(query, key, value, cross_mask)
        else:
            query, own_key, own_value = layer.query_key_value(normalized)
            key, value = torch.cat([key, rotate(own_key, rotary)], dim=3), torch.cat([value, own_value], dim=3)
            attended = attention(rotate(query, query_rotary), key, value, joint_mask)
        hidden = hidden + layer.output("self_attn.o_proj", attended)
        hidden = hidden + gated_mlp(layer, rms_norm(layer, "post_attention_layernorm", hidden))
    hidden = rms_norm(Layer(weights, EXPERT), "norm", hidden)
    return channels_last(linear(hidden, weights["model.action_out_proj.weight"], weights["model.action_out_proj.bias"]))


def is_cross_attention(index: int) -> bool:
    return index % CONFIG["self_attn_every_n_layers"] != 0


class Layer:
    """The weights of one transformer layer."""

    def __init__(self, weights: dict[str, Tensor], prefix: str) -> None:
        self.weights, self.prefix = weights, prefix

    def __getitem__(self, name: str) -> Tensor:
        return self.weights[self.prefix + name]

    def linear(self, name: str, hidden: Tensor) -> Tensor:
        return linear(hidden, self[name + ".weight"], self.bias(name))

    def bias(self, name: str) -> Tensor | None:
        return self.weights.get(f"{self.prefix}{name}.bias")

    def query(self, hidden: Tensor) -> Tensor:
        """The query heads that share a key, side by side on the token axis, so that no key or value is repeated.

        Attention's division by sqrt(HEAD_DIM) is already in the weights.
        """
        weight, bias = self.first_queries_first(self["self_attn.q_proj.weight"]), self.bias("self_attn.q_proj")
        query = linear(hidden, weight * HEAD_DIM**-0.5, None if bias is None else bias * HEAD_DIM**-0.5)
        return split_heads(join(query.split(query.shape[1] // self.queries_per_key(), dim=1), dim=3))

    def query_key_value(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Three projections, because the compiler's simulation rejects one joined projection of 1,024 patches."""
        key, value = (split_heads(self.linear(f"self_attn.{name}_proj", hidden)) for name in "kv")
        return self.query(hidden), key, value

    def output(self, name: str, attended: Tensor) -> Tensor:
        """The output projection, after moving the query heads that share a key back to the channels."""
        joined = join(attended.split(attended.shape[3] // self.queries_per_key(), dim=3), dim=1)
        weight = self.first_queries_first(self[name + ".weight"].T).T
        return linear(joined, weight, self.bias(name))

    def first_queries_first(self, weight: Tensor) -> Tensor:
        """Order the query heads as the first one of every key, then the second one of every key, and so on."""
        heads = weight.unflatten(0, (-1, self.queries_per_key(), HEAD_DIM))
        return heads.transpose(0, 1).flatten(0, 2)

    def queries_per_key(self) -> int:
        return len(self["self_attn.q_proj.weight"]) // len(self["self_attn.k_proj.weight"])


def linear(hidden: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    from torch.nn import functional as F

    return F.conv2d(hidden, weight[:, :, None, None], bias)


def channels_first(tokens: Tensor) -> Tensor:
    """[1, tokens, channels] to [1, channels, 1, tokens]."""
    return tokens.transpose(1, 2).unsqueeze(2)


def channels_last(hidden: Tensor) -> Tensor:
    return hidden.squeeze(2).transpose(1, 2)


def split_heads(hidden: Tensor) -> Tensor:
    """[1, heads * HEAD_DIM, 1, tokens] to [1, HEAD_DIM, heads, tokens]."""
    import torch

    return torch.cat(hidden.split(HEAD_DIM, dim=1), dim=2)


def merge_heads(heads: Tensor) -> Tensor:
    return join(heads.split(1, dim=2), dim=1)


def join(parts: Sequence[Tensor], dim: int) -> Tensor:
    import torch

    return torch.cat(parts, dim=dim) if len(parts) > 1 else parts[0]


def attention(query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None = None) -> Tensor:
    """Attention with its softmax over the channel axis."""
    import torch

    # n batch, h head, w query token. Scores: c channel, q key token. Attended: c key token, q value channel.
    scores = torch.einsum("nchw,nchq->nqhw", query, key)
    if mask is not None:
        scores = scores + mask
    return merge_heads(torch.einsum("nchw,nqhc->nqhw", scores.softmax(dim=1), value))


def key_mask(prefix_mask: Tensor) -> Tensor:
    """The mask of the prefix tokens on the scores' key axis."""
    return prefix_mask[:, :, :PREFIX_TOKENS].reshape(1, PREFIX_TOKENS, 1, 1)


def rotary_embedding(positions: Tensor) -> Tensor:
    """[1, positions, HEAD_DIM]: the cosines, then the sines."""
    import torch

    frequencies = ROTARY_BASE ** (-torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM)
    angles = positions[:, None] * frequencies
    return torch.cat([angles.cos(), angles.sin()], dim=1).float()[None]


def rotate(heads: Tensor, rotary: Tensor) -> Tensor:
    import torch

    (first, second), (cosine, sine) = heads.split(HEAD_DIM // 2, dim=1), rotary.split(HEAD_DIM // 2, dim=1)
    return torch.cat([first * cosine - second * sine, second * cosine + first * sine], dim=1)


def rms_norm(layer: Layer, name: str, hidden: Tensor) -> Tensor:
    """In the one form the compiler recognizes as RMSNorm."""
    import torch

    root = torch.sqrt((hidden * hidden).mean(1, keepdim=True) + RMS_NORM_EPSILON)
    return hidden / root * layer[name + ".weight"].reshape(1, -1, 1, 1)


def layer_norm(layer: Layer, name: str, hidden: Tensor) -> Tensor:
    from torch.nn import functional as F

    scale, shift = layer[name + ".weight"], layer[name + ".bias"]
    return F.layer_norm(hidden.permute(0, 2, 3, 1), scale.shape, scale, shift, LAYER_NORM_EPSILON).permute(0, 3, 1, 2)


def gated_mlp(layer: Layer, hidden: Tensor) -> Tensor:
    from torch.nn import functional as F

    return layer.linear(
        "mlp.down_proj", F.silu(layer.linear("mlp.gate_proj", hidden)) * layer.linear("mlp.up_proj", hidden)
    )


def tanh_gelu(hidden: Tensor) -> Tensor:
    """The checkpoint's tanh GELU, exactly, written with the sigmoid the MLA runs."""
    scale = 2 * math.sqrt(2 / math.pi)
    return hidden * (hidden * (hidden * hidden * (0.044715 * scale) + scale)).sigmoid()
