"""Rebuild GR00T N1.7's vision encoder, LLM and action expert as 4D convolutions and export them for convert.py."""

from __future__ import annotations

import functools
import json
import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import fold_constants, validate_export
from utils import surgery_helpers as graph

if TYPE_CHECKING:
    from torch import Tensor

IMAGE_SIZE, PATCH_SIZE = 256, 16
PATCH_ROWS = IMAGE_SIZE // PATCH_SIZE
PATCHES = PATCH_ROWS**2
# The vision encoder joins 2 x 2 patches into one image token.
MERGE = 2
TOKEN_ROWS = PATCH_ROWS // MERGE
IMAGE_TOKENS = TOKEN_ROWS**2
CAMERAS = ("scene", "wrist")
# The prompt has 4 tokens before the scene image, 2 vision markers between the images, then the instruction.
TEXT_BEFORE_IMAGES = (4, 2)
TEXT_TOKENS = 80
# The LLM's rows: both images, then the padded text. Positions and masks keep the order the prompt has.
IMAGE_ROWS = len(CAMERAS) * IMAGE_TOKENS
ROWS = IMAGE_ROWS + TEXT_TOKENS

VISION_LAYERS, LLM_LAYERS, CONTEXT_LAYERS, BLOCKS = 24, 16, 4, 32
VISION_WIDTH, LLM_WIDTH, EXPERT_WIDTH = 1024, 2048, 1536
VISION_HEAD_DIM, LLM_HEAD_DIM, CONTEXT_HEAD_DIM, EXPERT_HEAD_DIM = 64, 128, 64, 48
EXPERT_HEADS = EXPERT_WIDTH // EXPERT_HEAD_DIM
# The LLM has 16 query heads and 8 key and value heads.
QUERIES_PER_KEY = 2
# The LLM adds features of these vision layers to its image rows, one after each of its first layers.
DEEPSTACK_LAYERS = (5, 11, 17)
# Position embeddings are learned for a 48 x 48 grid of patches.
POSITION_ROWS = 48
VISION_ROTARY_BASE, LLM_ROTARY_BASE = 10_000, 5_000_000
# How many of the LLM's rotary frequencies the height and the width of an image token each set.
IMAGE_FREQUENCIES = 20

ACTION_HORIZON, PADDED_VALUES, STATE_VALUES = 40, 132, 8
STATE_ACTION_ROWS = 1 + ACTION_HORIZON
DENOISING_STEPS, TIME_BUCKETS = 4, 1000
# Row of the weights that differ per robot: libero_sim in embodiment_id.json.
ROBOT = 2
# step_modulation holds a scale and a shift for each block and for the output, then the time's part of the actions.
OUTPUT_ROW, TIME_ROW = 2 * BLOCKS, 2 * BLOCKS + 2
MODULATION_ROWS = TIME_ROW + 1
# Added to the attention scores of tokens a query must not read. BF16 rounds float32's minimum to minus infinity.
MASK_VALUE = -10_000.0

# An ONNX file holds at most 2 GB, so a second part of the LLM starts at this layer.
LLM_CUT = 8
# The action expert runs in every denoising step and stays whole, so its weights go into this file beside its graph.
EXPERT_WEIGHTS_FILE = "action_expert.onnx.ext"

IMAGE_TOKENS_SHAPE = [1, IMAGE_TOKENS, LLM_WIDTH]
VISION_OUTPUTS = {
    "image_tokens": IMAGE_TOKENS_SHAPE,
    **{f"deepstack_{layer}": IMAGE_TOKENS_SHAPE for layer in DEEPSTACK_LAYERS},
}
# Blocks 0, 4, 8, ... of the action expert read the text and blocks 2, 6, 10, ... the images. The LLM returns their keys
# and values, because no denoising step changes them. One tensor holds those of two blocks.
KEY_VALUE_BLOCKS = {
    f"{'image' if block % 4 else 'text'}_keys_values_{block}": (block, block + 4)
    for block in range(BLOCKS)
    if block % 8 in (0, 2)
}
KEYS_VALUES = {
    name: [1, EXPERT_HEAD_DIM, 2 * len(blocks) * EXPERT_HEADS, TEXT_TOKENS if name.startswith("text") else IMAGE_ROWS]
    for name, blocks in KEY_VALUE_BLOCKS.items()
}
TEXT_MASK = {"text_mask": [1, 1, TEXT_TOKENS]}
# Each component's inputs, in the order its first ELF reads them, and its outputs.
INPUTS = {
    "vision": {"image": [1, 3, IMAGE_SIZE, IMAGE_SIZE]},
    "llm": {
        **{f"{camera}_image_tokens": IMAGE_TOKENS_SHAPE for camera in CAMERAS},
        "text_embeddings": [1, TEXT_TOKENS, LLM_WIDTH],
        **{f"{camera}_deepstack_{layer}": IMAGE_TOKENS_SHAPE for layer in DEEPSTACK_LAYERS for camera in CAMERAS},
        **TEXT_MASK,
    },
    "action_expert": {
        "state": [1, 1, STATE_VALUES],
        "noisy_actions": [1, ACTION_HORIZON, PADDED_VALUES],
        "step_modulation": [1, MODULATION_ROWS, EXPERT_WIDTH],
        # Block 0 reads the mask right after its keys and values.
        "text_keys_values_0": KEYS_VALUES["text_keys_values_0"],
        **TEXT_MASK,
        **KEYS_VALUES,
    },
}
OUTPUTS = {
    "vision": VISION_OUTPUTS,
    "llm": KEYS_VALUES,
    "action_expert": {"velocity": [1, ACTION_HORIZON, PADDED_VALUES]},
}
COMPONENTS = tuple(INPUTS)
# Neat gives the package inputs only to the first part, so a part of the LLM hands the text mask on with its rows. These
# are the rows and channels of each tensor in that one output, padded to LLM_WIDTH channels.
LLM_ROWS = {"hidden": (ROWS, LLM_WIDTH), "text_mask": (1, TEXT_TOKENS)}

VISION = "backbone.model.model.visual."
LLM = "backbone.model.model.language_model.layers."
ACTION_HEAD = "action_head."
# The settings of config.json that the rewrite relies on.
CONFIG = {
    "model_type": "Gr00tN1d7",
    "select_layer": LLM_LAYERS,
    "backbone_embedding_dim": LLM_WIDTH,
    "action_horizon": ACTION_HORIZON,
    "max_action_dim": PADDED_VALUES,
    "max_state_dim": PADDED_VALUES,
    "num_inference_timesteps": DENOISING_STEPS,
    "num_timestep_buckets": TIME_BUCKETS,
    "use_alternate_vl_dit": True,
    "add_pos_embed": True,
}


class Part(NamedTuple):
    """One ONNX graph. The parts of a component run in order and hand each other tensors by name."""

    name: str
    inputs: dict[str, list[int]]
    outputs: dict[str, list[int]]
    network: Callable[..., Any]


def component_parts() -> dict[str, list[Part]]:
    """The graphs of each component, in the order they run."""
    llm_rows = [1, sum(rows for rows, _ in LLM_ROWS.values()), LLM_WIDTH]
    return {
        "vision": [Part("vision", INPUTS["vision"], OUTPUTS["vision"], vision)],
        "llm": [
            Part("llm_0", INPUTS["llm"], {"llm_rows_0": llm_rows}, first_llm_layers),
            Part("llm_1", {"llm_rows_0": llm_rows}, {"llm_rows_1": llm_rows}, last_llm_layers),
            Part("llm_2", {"llm_rows_1": llm_rows}, OUTPUTS["llm"], context_layers),
        ],
        "action_expert": [Part("action_expert", INPUTS["action_expert"], OUTPUTS["action_expert"], action_expert)],
    }


def prepare_model(source: Path, output_dir: Path) -> list[Path]:
    """Export every part of the original checkpoint, in component_parts() order."""
    weights = load_weights(source)
    graphs = []
    for parts in component_parts().values():
        for part in parts:
            graphs.append(output_dir / f"{part.name}.onnx")
            export_part(part, weights, graphs[-1])

    return graphs


@functools.cache  # The export, the policy files and the original policy all read the same tensors.
def load_weights(source: Path) -> Weights:
    """The checkpoint, after checking the settings the rewrite relies on. source is its config.json."""
    from safetensors.torch import load_file

    config = json.loads(source.read_text(encoding="utf-8"))
    differing = {name: config.get(name) for name, value in CONFIG.items() if config.get(name) != value}
    if differing:
        raise ValueError(f"Unsupported GR00T N1.7 checkpoint: config.json has {differing}")

    tensors = {}
    for path in sorted(source.parent.glob("model-*.safetensors")):
        tensors |= load_file(path)

    return Weights(tensors)


class Weights:
    """The checkpoint's tensors under one prefix, in float32."""

    def __init__(self, tensors: dict[str, Tensor], prefix: str = "") -> None:
        self.tensors, self.prefix = tensors, prefix

    def __getitem__(self, name: str) -> Tensor:
        return self.tensors[self.prefix + name].float()

    def under(self, prefix: str) -> Weights:
        return Weights(self.tensors, self.prefix + prefix)

    def bias(self, name: str) -> Tensor | None:
        return self[f"{name}.bias"] if f"{self.prefix}{name}.bias" in self.tensors else None

    def linear(self, name: str, hidden: Tensor, scale: float = 1.0) -> Tensor:
        bias = self.bias(name)
        return linear(hidden, self[f"{name}.weight"] * scale, None if bias is None else bias * scale)

    def robot(self, name: str) -> tuple[Tensor, Tensor]:
        """Weight and bias of a layer that has one set per robot. GR00T multiplies from the left."""
        layer = f"{self.prefix}{name}."
        return self.tensors[f"{layer}W"][ROBOT].float().T, self.tensors[f"{layer}b"][ROBOT].float()


def export_part(part: Part, weights: Weights, path: Path) -> None:
    if part.name == "action_expert":
        # Above 2 GB torch writes each weight to its own file beside the graph, so it gets a directory of its own.
        with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
            exported = Path(temporary) / path.name
            export_network(part, weights, exported)
            graph.save_export(exported, path, EXPERT_WEIGHTS_FILE)
        return

    export_network(part, weights, path)
    fold_constants(path)
    validate_export(path, part.inputs, part.outputs, forbidden_ops=("Shape", "Constant", "Expand"))


def export_network(part: Part, weights: Weights, path: Path) -> None:
    import torch

    class Network(torch.nn.Module):
        def forward(self, *tensors: Tensor) -> Any:
            return part.network(weights, *tensors)

    with torch.inference_mode():
        torch.onnx.export(
            Network().eval(),
            tuple(torch.zeros(shape) for shape in part.inputs.values()),
            str(path),
            input_names=list(part.inputs),
            output_names=list(part.outputs),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )


# Each network below takes and returns [1, tokens, channels] tensors and works on [1, channels, 1, tokens], so every
# projection is a 1 x 1 convolution and the MLA needs no transpose.


def vision(weights: Weights, image: Tensor) -> tuple[Tensor, ...]:
    """Qwen3-VL's vision encoder, returning the image tokens and the features of the deepstack layers."""
    import torch
    from torch.nn import functional as F

    weights = weights.under(VISION)
    # The encoder reads pairs of video frames. A still image is the same frame twice, so the two kernels add up.
    kernel = weights["patch_embed.proj.weight"].sum(dim=2)
    hidden = F.conv2d(image, kernel, weights["patch_embed.proj.bias"], stride=PATCH_SIZE)
    positions = weights["pos_embed.weight"].T.reshape(1, VISION_WIDTH, POSITION_ROWS, POSITION_ROWS)
    hidden = hidden + F.interpolate(positions, size=(PATCH_ROWS, PATCH_ROWS), mode="bilinear", align_corners=True)
    hidden = hidden.reshape(1, VISION_WIDTH, 1, PATCHES)

    patches = torch.arange(PATCHES)
    angles = [
        rotary_angles(axis, VISION_HEAD_DIM // 2, VISION_ROTARY_BASE)
        for axis in (patches // PATCH_ROWS, patches % PATCH_ROWS)
    ]
    rotary = rotary_embedding(torch.cat(angles, dim=1))

    deepstack = []
    for index in range(VISION_LAYERS):
        layer = weights.under(f"blocks.{index}.")
        normalized = layer_norm(hidden, 1e-6, layer["norm1.weight"], layer["norm1.bias"])
        # Attention's division by sqrt(VISION_HEAD_DIM) goes into the query's third of the weights.
        scale = torch.tensor([VISION_HEAD_DIM**-0.5, 1, 1]).repeat_interleave(VISION_WIDTH)
        projected = linear(normalized, layer["attn.qkv.weight"] * scale[:, None], layer["attn.qkv.bias"] * scale)
        query, key, value = (split_heads(part, VISION_HEAD_DIM) for part in projected.split(VISION_WIDTH, dim=1))
        hidden = hidden + layer.linear("attn.proj", attention(rotate(query, rotary), rotate(key, rotary), value))
        normalized = layer_norm(hidden, 1e-6, layer["norm2.weight"], layer["norm2.bias"])
        hidden = hidden + layer.linear("mlp.linear_fc2", gelu(layer.linear("mlp.linear_fc1", normalized)))
        if index in DEEPSTACK_LAYERS:
            deepstack.append(deepstack_features(weights.under(f"deepstack_merger_list.{len(deepstack)}."), hidden))

    return image_tokens(weights.under("merger."), hidden), *deepstack


def deepstack_features(merger: Weights, hidden: Tensor) -> Tensor:
    """Stack each 2 x 2 patches, row by row, into one token's channels, then normalize and project them together."""
    import torch
    from torch.nn import functional as F

    grid = hidden.reshape(1, VISION_WIDTH, PATCH_ROWS, PATCH_ROWS)
    corners = [grid[:, :, row::MERGE, column::MERGE] for row in range(MERGE) for column in range(MERGE)]
    merged = torch.cat(corners, dim=1).reshape(1, MERGE**2 * VISION_WIDTH, 1, IMAGE_TOKENS)
    merged = layer_norm(merged, 1e-6, merger["norm.weight"], merger["norm.bias"])
    # Both mergers use the exact GELU, unlike the encoder's layers.
    return channels_last(merger.linear("linear_fc2", F.gelu(merger.linear("linear_fc1", merged))))


def image_tokens(merger: Weights, hidden: Tensor) -> Tensor:
    """The same without a joint norm, so stacking and projecting 2 x 2 patches is one convolution."""
    from torch.nn import functional as F

    normalized = layer_norm(hidden, 1e-6, merger["norm.weight"], merger["norm.bias"])
    grid = normalized.reshape(1, VISION_WIDTH, PATCH_ROWS, PATCH_ROWS)
    kernel = merger["linear_fc1.weight"].reshape(-1, MERGE, MERGE, VISION_WIDTH).permute(0, 3, 1, 2)
    merged = F.conv2d(grid, kernel, merger["linear_fc1.bias"], stride=MERGE)
    return channels_last(merger.linear("linear_fc2", F.gelu(merged)).reshape(1, LLM_WIDTH, 1, IMAGE_TOKENS))


def first_llm_layers(weights: Weights, *inputs: Tensor) -> Tensor:
    """The LLM's first layers, which also read the vision encoder's outputs and the text embeddings."""
    import torch

    scene_tokens, wrist_tokens, text, *features, text_mask = (channels_first(tensor) for tensor in inputs)
    deepstack = list(zip(features[::2], features[1::2], strict=True))
    hidden = llm_layers(range(LLM_CUT), weights, torch.cat([scene_tokens, wrist_tokens, text], dim=3), deepstack)
    return join_rows(hidden, text_mask)


def last_llm_layers(weights: Weights, llm_rows: Tensor) -> Tensor:
    hidden, text_mask = split_rows(llm_rows, LLM_ROWS)
    return join_rows(llm_layers(range(LLM_CUT, LLM_LAYERS), weights, hidden), text_mask)


def llm_layers(layers: range, weights: Weights, hidden: Tensor, deepstack: Sequence[tuple[Tensor, ...]] = ()) -> Tensor:
    """Layers of Qwen3. deepstack holds the features of both images that the first layers add to the image rows."""
    import torch

    positions = row_positions()
    rotary = rotary_embedding(row_angles(positions))
    # A row reads itself and what comes before it in the prompt.
    order = positions["order"]
    mask = torch.where(order[:, None] > order[None], MASK_VALUE, 0.0).reshape(1, ROWS, 1, ROWS)
    # Query heads that share a key sit side by side on the token axis, so that no key or value is repeated.
    query_mask = torch.cat([mask] * QUERIES_PER_KEY, dim=3)
    query_rotary = tuple(torch.cat([part] * QUERIES_PER_KEY, dim=3) for part in rotary)

    for index in layers:
        layer = weights.under(f"{LLM}{index}.")
        normalized = rms_norm(hidden, layer["input_layernorm.weight"])
        query, key, value = (layer[f"self_attn.{name}_proj.weight"] for name in "qkv")
        projected = linear(normalized, torch.cat([first_queries_first(query), key, value]))
        *queries, key, value = (split_heads(part, LLM_HEAD_DIM) for part in projected.split(len(key), dim=1))
        # Attention's division by sqrt(LLM_HEAD_DIM) goes into the query's norm.
        query_scale = layer["self_attn.q_norm.weight"] * LLM_HEAD_DIM**-0.5
        query = rotate(rms_norm(torch.cat(queries, dim=3), query_scale), query_rotary)
        key = rotate(rms_norm(key, layer["self_attn.k_norm.weight"]), rotary)
        attended = torch.cat(attention(query, key, value, query_mask).split(ROWS, dim=3), dim=1)
        hidden = hidden + linear(attended, first_queries_first(layer["self_attn.o_proj.weight"].T).T)
        hidden = hidden + gated_mlp(layer, rms_norm(hidden, layer["post_attention_layernorm.weight"]))
        if index < len(deepstack):
            hidden = hidden + torch.cat([*deepstack[index], torch.zeros(1, LLM_WIDTH, 1, TEXT_TOKENS)], dim=3)

    return hidden


def first_queries_first(weight: Tensor) -> Tensor:
    """Order the query heads as the first one of every key, then the second one of every key."""
    return weight.unflatten(0, (-1, QUERIES_PER_KEY, LLM_HEAD_DIM)).transpose(0, 1).flatten(0, 2)


def row_positions() -> dict[str, Tensor]:
    """Qwen's time, height and width position of each LLM row, and the row's order in the prompt."""
    import torch

    image, text = torch.arange(IMAGE_TOKENS), torch.arange(TEXT_TOKENS)
    first, between = TEXT_BEFORE_IMAGES
    second = first + between
    # An image takes TOKEN_ROWS positions, although it has more tokens.
    images = [first, second + TOKEN_ROWS]
    text_time = text + TOKEN_ROWS * ((text >= first).long() + (text >= second).long())
    text_order = text + IMAGE_TOKENS * ((text >= first).long() + (text >= second).long())
    return {
        "time": torch.cat([*(torch.full_like(image, start) for start in images), text_time]),
        "height": torch.cat([*(start + image // TOKEN_ROWS for start in images), text_time]),
        "width": torch.cat([*(start + image % TOKEN_ROWS for start in images), text_time]),
        "order": torch.cat([image + first, image + second + IMAGE_TOKENS, text_order]),
    }


def row_angles(positions: dict[str, Tensor]) -> Tensor:
    """Qwen3-VL interleaves the frequencies: every third one follows the height, the next the width."""
    angles = {
        name: rotary_angles(positions[name], LLM_HEAD_DIM, LLM_ROTARY_BASE) for name in ("time", "height", "width")
    }
    mixed = angles["time"].clone()
    for offset, name in ((1, "height"), (2, "width")):
        mixed[:, offset : 3 * IMAGE_FREQUENCIES : 3] = angles[name][:, offset : 3 * IMAGE_FREQUENCIES : 3]
    return mixed


def context_layers(weights: Weights, llm_rows: Tensor) -> tuple[Tensor, ...]:
    """The action head's layers that read the LLM's rows, then the keys and values that its cross-attention reads."""
    import torch

    hidden, text_mask = split_rows(llm_rows, LLM_ROWS)
    weights = weights.under(ACTION_HEAD)
    mask = torch.cat([torch.zeros(1, IMAGE_ROWS, 1, 1), text_mask], dim=1)
    hidden = layer_norm(hidden, 1e-5, weights["vlln.weight"], weights["vlln.bias"])
    for index in range(CONTEXT_LAYERS):
        layer = weights.under(f"vl_self_attention.transformer_blocks.{index}.")
        normalized = layer_norm(hidden, 1e-5, layer["norm1.weight"], layer["norm1.bias"])
        hidden = hidden + expert_attention(layer, normalized, CONTEXT_HEAD_DIM, mask)
        hidden = hidden + feed_forward(layer, layer_norm(hidden, 1e-5, layer["norm3.weight"], layer["norm3.bias"]))

    images, text = hidden.split([IMAGE_ROWS, TEXT_TOKENS], dim=3)
    keys_values = []
    for blocks in KEY_VALUE_BLOCKS.values():
        rows = images if blocks[0] % 4 else text
        pairs = [key_and_value(expert_block(weights, index), rows, EXPERT_HEAD_DIM) for index in blocks]
        keys_values.append(torch.cat([tensor for pair in pairs for tensor in pair], dim=2))
    return tuple(keys_values)


def action_expert(weights: Weights, *inputs: Tensor) -> Tensor:
    """One denoising step: the layers that encode the state and the actions, the blocks, and the velocity's layers."""
    import torch
    from torch.nn import functional as F

    named = dict(zip(INPUTS["action_expert"], inputs, strict=True))
    state, actions, step_modulation, text_mask = (
        channels_first(named[name]) for name in ("state", "noisy_actions", "step_modulation", "text_mask")
    )
    weights = weights.under(ACTION_HEAD)
    weight, bias = weights.robot("state_encoder.layer1")
    state = linear(F.relu(linear(state, weight[:, :STATE_VALUES], bias)), *weights.robot("state_encoder.layer2"))
    # GR00T joins the projected actions and the time embedding, then applies one layer to both. The part that the time
    # adds is in step_modulation.
    weight, bias = weights.robot("action_encoder.W2")
    first_weight, first_bias = weights.robot("action_encoder.W1")
    weight = weight[:, :EXPERT_WIDTH]
    actions = linear(actions, weight @ first_weight, weight @ first_bias + bias)
    actions = F.silu(actions + step_modulation[:, :, :, TIME_ROW:])
    positions = weights["position_embedding.weight"][None, :ACTION_HORIZON]
    actions = linear(actions, *weights.robot("action_encoder.W3")) + channels_first(positions)

    context = {}
    for name, blocks in KEY_VALUE_BLOCKS.items():
        keys_values = named[name].split(EXPERT_HEADS, dim=2)
        context.update(zip(blocks, zip(keys_values[::2], keys_values[1::2], strict=True), strict=True))

    hidden = torch.cat([state, actions], dim=3)
    # Even blocks read the text or the images in turn, odd blocks the state and actions.
    for index in range(BLOCKS):
        block = expert_block(weights, index)
        normalized = modulate(layer_norm(hidden, 1e-5), step_modulation, 2 * index)
        mask = None if index % 4 else text_mask
        hidden = hidden + expert_attention(block, normalized, EXPERT_HEAD_DIM, mask, context.get(index))
        hidden = hidden + feed_forward(block, layer_norm(hidden, 1e-5))

    actions = modulate(layer_norm(hidden[:, :, :, 1:], 1e-6), step_modulation, OUTPUT_ROW)
    # Two linear layers in a row are one.
    weight, bias = weights.robot("action_decoder.layer1")
    bias = weight @ weights["model.proj_out_2.bias"] + bias
    actions = F.relu(linear(actions, weight @ weights["model.proj_out_2.weight"], bias))
    return channels_last(linear(actions, *weights.robot("action_decoder.layer2")))


def expert_block(action_head: Weights, index: int) -> Weights:
    return action_head.under(f"model.transformer_blocks.{index}.")


def modulate(hidden: Tensor, step_modulation: Tensor, row: int) -> Tensor:
    return hidden * step_modulation[:, :, :, row : row + 1] + step_modulation[:, :, :, row + 1 : row + 2]


def step_modulation(weights: Weights) -> Tensor:
    """[steps, MODULATION_ROWS, EXPERT_WIDTH]: all that the action expert takes from the time, for each step.

    A scale row is GR00T's 1 + scale. Block rows come first, two per block, then OUTPUT_ROW and TIME_ROW.
    """
    import torch
    from torch.nn import functional as F

    weights = weights.under(ACTION_HEAD)
    time_weight = weights.robot("action_encoder.W2")[0][:, EXPERT_WIDTH:]

    steps = []
    for step in range(DENOISING_STEPS):
        time = step * TIME_BUCKETS // DENOISING_STEPS
        embedding = weights.under("model.timestep_encoder.timestep_embedder.")
        angles = time * torch.exp(-math.log(10_000) * torch.arange(128) / 127)
        hidden = F.linear(
            torch.cat([angles.cos(), angles.sin()]), embedding["linear_1.weight"], embedding["linear_1.bias"]
        )
        hidden = F.silu(F.linear(F.silu(hidden), embedding["linear_2.weight"], embedding["linear_2.bias"]))

        rows = []
        for index in range(BLOCKS):
            norm = weights.under(f"model.transformer_blocks.{index}.norm1.linear.")
            scale, shift = F.linear(hidden, norm["weight"], norm["bias"]).chunk(2)
            rows += [1 + scale, shift]
        shift, scale = F.linear(hidden, weights["model.proj_out_1.weight"], weights["model.proj_out_1.bias"]).chunk(2)
        angles = time * torch.exp(-math.log(10_000) * torch.arange(EXPERT_WIDTH // 2) / (EXPERT_WIDTH // 2))
        steps.append(torch.stack([*rows, 1 + scale, shift, time_weight @ torch.cat([angles.sin(), angles.cos()])]))

    return torch.stack(steps)


def expert_attention(
    layer: Weights,
    hidden: Tensor,
    head_dim: int,
    mask: Tensor | None = None,
    read: Sequence[Tensor] | None = None,
) -> Tensor:
    """Attention of hidden to the key and value in read, or to itself."""
    # Unlike in the other two networks, one convolution for all three projections takes the MLA longer here.
    query = split_heads(layer.linear("attn1.to_q", hidden, scale=head_dim**-0.5), head_dim)
    key, value = read or key_and_value(layer, hidden, head_dim)
    return layer.linear("attn1.to_out.0", attention(query, key, value, mask))


def key_and_value(layer: Weights, hidden: Tensor, head_dim: int) -> list[Tensor]:
    return [split_heads(layer.linear(f"attn1.to_{name}", hidden), head_dim) for name in "kv"]


def feed_forward(layer: Weights, hidden: Tensor) -> Tensor:
    return layer.linear("ff.net.2", gelu(layer.linear("ff.net.0.proj", hidden)))


def gated_mlp(layer: Weights, hidden: Tensor) -> Tensor:
    from torch.nn import functional as F

    # One convolution for both projections would make a whole layer take 2.07 instead of 1.42 ms on the MLA.
    gate, up = layer.linear("mlp.gate_proj", hidden), layer.linear("mlp.up_proj", hidden)
    return layer.linear("mlp.down_proj", F.silu(gate) * up)


def linear(hidden: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    from torch.nn import functional as F

    return F.conv2d(hidden, weight[:, :, None, None], bias)


def channels_first(tokens: Tensor) -> Tensor:
    """[1, tokens, channels] to [1, channels, 1, tokens]."""
    return tokens.transpose(1, 2).unsqueeze(2)


def channels_last(hidden: Tensor) -> Tensor:
    return hidden.squeeze(2).transpose(1, 2)


def join_rows(*tensors: Tensor) -> Tensor:
    """What a part hands to the next one, as a single [1, rows, LLM_WIDTH] tensor."""
    import torch

    def padded(rows: Tensor) -> Tensor:
        missing = LLM_WIDTH - rows.shape[1]
        return torch.cat([rows, torch.zeros(1, missing, 1, rows.shape[3])], dim=1) if missing else rows

    return channels_last(torch.cat([padded(rows) for rows in tensors], dim=3))


def split_rows(joined: Tensor, shapes: Mapping[str, tuple[int, int]]) -> list[Tensor]:
    parts = channels_first(joined).split([rows for rows, _ in shapes.values()], dim=3)
    return [part[:, :channels] for part, (_, channels) in zip(parts, shapes.values(), strict=True)]


def split_heads(hidden: Tensor, head_dim: int) -> Tensor:
    """[1, heads * head_dim, 1, tokens] to [1, head_dim, heads, tokens]."""
    import torch

    return torch.cat(hidden.split(head_dim, dim=1), dim=2)


def merge_heads(heads: Tensor) -> Tensor:
    import torch

    return torch.cat(heads.split(1, dim=2), dim=1)


def attention(query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None = None) -> Tensor:
    """Attention with its softmax over the channel axis."""
    import torch

    # n batch, h head, w query token. Scores: c channel, q key token. Attended: c key token, q value channel.
    scores = torch.einsum("nchw,nchq->nqhw", query, key)
    if mask is not None:
        scores = scores + mask
    return merge_heads(torch.einsum("nchw,nqhc->nqhw", scores.softmax(dim=1), value))


def rotary_angles(positions: Tensor, size: int, base: int) -> Tensor:
    import torch

    return positions[:, None] * base ** (-torch.arange(0, size, 2, dtype=torch.float64) / size)


def rotary_embedding(angles: Tensor) -> tuple[Tensor, Tensor]:
    """The cosines and the sines, each [1, channels, 1, tokens]."""
    angles = angles.float()[None]
    return channels_first(angles.cos()), channels_first(angles.sin())


def rotate(heads: Tensor, rotary: tuple[Tensor, Tensor]) -> Tensor:
    import torch

    (first, second), (cosine, sine) = heads.split(rotary[0].shape[1], dim=1), rotary
    return torch.cat([first * cosine - second * sine, second * cosine + first * sine], dim=1)


def rms_norm(hidden: Tensor, scale: Tensor) -> Tensor:
    """In the one form the compiler recognizes as RMSNorm."""
    import torch

    return hidden / torch.sqrt((hidden * hidden).mean(1, keepdim=True) + 1e-6) * scale.reshape(1, -1, 1, 1)


def layer_norm(hidden: Tensor, epsilon: float, scale: Tensor | None = None, shift: Tensor | None = None) -> Tensor:
    from torch.nn import functional as F

    channels = hidden.permute(0, 2, 3, 1)
    return F.layer_norm(channels, channels.shape[3:], scale, shift, epsilon).permute(0, 3, 1, 2)


def gelu(hidden: Tensor) -> Tensor:
    """The checkpoint's tanh GELU, exactly: (1 + tanh(z)) / 2 is sigmoid(2z), which keeps BF16's precision near zero."""
    scale = 2 * math.sqrt(2 / math.pi)
    return hidden * (hidden * (hidden * hidden * (0.044715 * scale) + scale)).sigmoid()
