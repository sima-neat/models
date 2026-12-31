"""Rebuild OpenFlyV2's vision encoder, LLM and action expert as 4D convolutions and export them for convert.py."""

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

IMAGE_HEIGHT, IMAGE_WIDTH, PATCH_SIZE = 192, 320, 16
PATCH_ROWS, PATCH_COLUMNS = IMAGE_HEIGHT // PATCH_SIZE, IMAGE_WIDTH // PATCH_SIZE
# The encoder joins 2 x 2 patches into one image token.
MERGE = 2
TOKEN_ROWS, TOKEN_COLUMNS = PATCH_ROWS // MERGE, PATCH_COLUMNS // MERGE
IMAGE_TOKENS = TOKEN_ROWS * TOKEN_COLUMNS

# The LLM reads the flight's memory, a fixed system text, the image, then the padded instruction. The memory is a
# heading, then the tokens of the 12 newest events. Each event joins the images at its start and end, and neighbors
# share one.
HEADING_TOKENS, EVENTS, EVENT_TOKENS, EVENT_STEPS = 4, 12, 6, 42
MEMORY_TOKENS, SYSTEM_TOKENS, PREFIX_TOKENS = HEADING_TOKENS + EVENTS * EVENT_TOKENS, 20, 512
FIRST_INSTRUCTION_TOKEN = MEMORY_TOKENS + SYSTEM_TOKENS + IMAGE_TOKENS
# The motion prior reads the history token, which stands this many tokens before the last one used.
TOKENS_AFTER_HISTORY = 2
ACTION_HORIZON, ACTION_VALUES = 12, 4
STATE_VALUES, PADDED_STATE_VALUES = 4, 16
MOTIONS = 4

VISION_LAYERS, LAYERS = 12, 24
VISION_WIDTH, LLM_WIDTH, EXPERT_WIDTH = 768, 1024, 640
VISION_HEAD_DIM, MEMORY_HEAD_DIM, HEAD_DIM = 64, 256, 256
# Each key and value head serves four query heads of the LLM and one of the action expert.
KEY_VALUE_HEADS, LLM_QUERIES_PER_KEY = 2, 4
# Every fourth layer is attention. The others are Gated DeltaNets, a linear attention with a state for each head.
ATTENTION_LAYERS = range(3, LAYERS, 4)
DELTA_HEADS, DELTA_HEAD_DIM = 16, 128
# The tokens whose updates of that state are solved at once.
CHUNK = 64
# The LLM's layers in each of its parts. All 24 in one program would take hours to compile.
LLM_PARTS = tuple(range(first, first + 4) for first in range(0, LAYERS, 4))

NORM_EPSILON, MOTION_NORM_EPSILON = 1e-6, 1e-5
VISION_ROTARY_BASE, ROTARY_BASE = 10_000, 10_000_000
# Attention rotates the first 64 of each head's 256 values.
ROTARY_DIM = 64
# Added to the attention scores of tokens a query must not read. Powers of two are exact in BF16, so the graphs can
# also turn the mask into exact zeros and ones. A later token counts less than padding, so that padding before the
# first token reads only padding and stays zero.
MASK_VALUE, CAUSAL_VALUE = -16_384.0, -32_768.0

# Shapes are [1, channels, height, tokens]. Neat's are channels last: [1, height, tokens, channels].
IMAGE_TOKENS_SHAPE = [1, LLM_WIDTH, 1, IMAGE_TOKENS]
HIDDEN_SHAPE = [1, LLM_WIDTH, 1, PREFIX_TOKENS]
MASK_SHAPE, STATE_SHAPE = [1, PREFIX_TOKENS, 1, 1], [1, PADDED_STATE_VALUES, 1, 1]
# The keys, then the values, of each attention layer in the LLM. The action expert reads them faster as one tensor for
# each layer than as slices of larger ones.
KEYS_VALUES = {f"keys_values_{index}": [1, HEAD_DIM, 2 * KEY_VALUE_HEADS, PREFIX_TOKENS] for index in ATTENTION_LAYERS}
STATE_FEATURES = 64
# Each component's inputs and outputs, in order. The inputs follow the compiled program, because Neat hands BF16 tensors
# to it by position.
INPUTS = {
    "vision": {"frame": [1, 3, IMAGE_HEIGHT, IMAGE_WIDTH]},
    "llm": {
        "prefix_embeddings": HIDDEN_SHAPE,
        "event_step_weights": [1, EVENT_STEPS, EVENTS, 1],
        "event_waypoints": [1, ACTION_VALUES, EVENTS, EVENT_STEPS],
        "event_image_tokens": [1, LLM_WIDTH, 1, (EVENTS + 1) * IMAGE_TOKENS],
        "prefix_mask": MASK_SHAPE,
        "state": STATE_SHAPE,
    },
    "action_expert": {
        "state": STATE_SHAPE,
        "noisy_actions": [1, ACTION_VALUES, 1, ACTION_HORIZON],
        "action_rotary": [1, ROTARY_DIM, 1, 1 + ACTION_HORIZON],
        # The first layer to read them comes before the mask.
        "keys_values_3": KEYS_VALUES["keys_values_3"],
        "prefix_mask": MASK_SHAPE,
        **KEYS_VALUES,
    },
}
OUTPUTS = {
    "vision": {"image_tokens": IMAGE_TOKENS_SHAPE},
    "llm": {
        **KEYS_VALUES,
        "motion_logits": [1, MOTIONS, 1, 1],
        "motion_coefficients": [1, 2 * MOTIONS, 1, 1],
    },
    "action_expert": {"velocity": [1, ACTION_VALUES, 1, ACTION_HORIZON]},
}
COMPONENTS = tuple(INPUTS)

VISION = "qwen3_5_with_expert.vlm_backbone.model.visual."
LLM = "qwen3_5_with_expert.vlm_backbone.model.language_model."
EXPERT = "qwen3_5_with_expert.expert."
MEMORY = "mam_memory_encoder."
MOTION = "motion_prior."
# The settings of config.json that the rewrite relies on.
CONFIG = {
    "chunk_size": ACTION_HORIZON,
    "history_size": 0,
    "image_max_pixels": 65_536,
    "mam_event_mode": "causal",
    "mam_m_max": EVENTS,
    "mam_max_seg_steps": EVENT_STEPS - 2,
    "mam_num_heads": LLM_WIDTH // MEMORY_HEAD_DIM,
    "mam_num_layers": 1,
    "mam_prompt_token_ids": [24343, 10650, 4779, 25],
    "mam_tokens_per_event": EVENT_TOKENS,
    "prefix_first_action_mask": True,
    "share_linear_attention_state": False,
    "state_dim": STATE_VALUES,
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
    """The checkpoint in float32 without its token embeddings, after checking the settings the rewrite relies on."""
    from safetensors.torch import load_file

    config = json.loads((source.parent / "config.json").read_text(encoding="utf-8"))
    differing = {name: config.get(name) for name, value in CONFIG.items() if config.get(name) != value}
    if differing:
        raise ValueError(f"Unsupported OpenFlyV2 checkpoint: config.json has {differing}")
    return {name: value.float() for name, value in load_file(source).items() if "embed_tokens" not in name}


def parts(component: str) -> dict[str, tuple[dict, dict]]:
    """The inputs and outputs of each graph that compile.py joins into the component's MPK, in run order."""
    if component != "llm":
        return {component: (INPUTS[component], OUTPUTS[component])}

    interfaces, earlier = {}, {}
    for layers in LLM_PARTS:
        inputs = INPUTS["llm"]
        if layers.start > 0:
            inputs = {f"hidden_{layers.start}": HIDDEN_SHAPE, "conditions": earlier["conditions"]}
        outputs = {f"hidden_{layers.stop}": HIDDEN_SHAPE}
        if layers.start == 0:
            # Neat hands the package's inputs to the first part only. The compiler keeps a tensor that a part only
            # passes on out of that part's ELF, so the mask leaves the first part joined to the state's features.
            outputs["conditions"] = [1, PREFIX_TOKENS + STATE_FEATURES, 1, 1]
        states = {
            f"{name}_{index}": [1, HEAD_DIM, KEY_VALUE_HEADS, PREFIX_TOKENS]
            for index in layers
            if index in ATTENTION_LAYERS
            for name in ("keys", "values")
        }
        outputs |= states
        if layers.stop == LAYERS:
            # Neat returns only what the last part writes, so that part joins each layer's keys and values.
            earlier.pop("conditions")
            inputs, outputs = {**inputs, **earlier}, OUTPUTS["llm"]
        interfaces[llm_part_name(layers)] = inputs, outputs
        earlier |= {name: shape for name, shape in outputs.items() if name in states or name == "conditions"}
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


# Each network below works on [1, channels, heads, tokens], so every projection is a 1 x 1 convolution.


def vision(weights: dict[str, Tensor], frame: Tensor) -> Tensor:
    """Qwen3.5's vision encoder. It takes the patches row by row, where Qwen orders them by image token."""
    import torch
    from torch.nn import functional as F

    encoder = Layer(weights, VISION)
    # The encoder reads two frames of a video at a time, and a photo as the same frame twice.
    patches = F.conv2d(
        frame, encoder["patch_embed.proj.weight"].sum(2), encoder["patch_embed.proj.bias"], stride=PATCH_SIZE
    )
    side = math.isqrt(len(encoder["pos_embed.weight"]))
    positions = encoder["pos_embed.weight"].T.reshape(1, VISION_WIDTH, side, side)
    positions = F.interpolate(positions, (PATCH_ROWS, PATCH_COLUMNS), mode="bilinear", align_corners=True)
    hidden = (patches + positions).reshape(1, VISION_WIDTH, 1, PATCH_ROWS * PATCH_COLUMNS)

    rows, columns = torch.meshgrid(torch.arange(PATCH_ROWS), torch.arange(PATCH_COLUMNS), indexing="ij")
    frequencies = rotary_frequencies(VISION_HEAD_DIM // 2, VISION_ROTARY_BASE)
    rotary = rotary_embedding(torch.cat([frequencies[:, None] * axis.reshape(1, -1) for axis in (rows, columns)]))
    for index in range(VISION_LAYERS):
        layer = Layer(weights, f"{VISION}blocks.{index}.")
        normalized = layer.layer_norm("norm1", hidden)
        projections = zip(
            layer["attn.qkv.weight"].split(VISION_WIDTH), layer["attn.qkv.bias"].split(VISION_WIDTH), strict=True
        )
        query, key, value = (
            split_heads(linear(normalized, *projection), VISION_HEAD_DIM) for projection in projections
        )
        attended = attention(rotate(query, rotary) * VISION_HEAD_DIM**-0.5, rotate(key, rotary), value)
        hidden = hidden + layer.linear("attn.proj", merge_heads(attended))
        widened = layer.linear("mlp.linear_fc1", layer.layer_norm("norm2", hidden))
        hidden = hidden + layer.linear("mlp.linear_fc2", tanh_gelu(widened))

    # Qwen joins the patches of an image token into one vector for its linear layer. That is a convolution.
    merger = Layer(weights, VISION + "merger.")
    grid = merger.layer_norm("norm", hidden).reshape(1, VISION_WIDTH, PATCH_ROWS, PATCH_COLUMNS)
    kernel = merger["linear_fc1.weight"].reshape(-1, MERGE, MERGE, VISION_WIDTH).permute(0, 3, 1, 2)
    tokens = F.conv2d(grid, kernel, merger["linear_fc1.bias"], stride=MERGE)
    return merger.linear("linear_fc2", F.gelu(tokens)).reshape(IMAGE_TOKENS_SHAPE)


def llm_part(layers: range) -> Callable[..., tuple[Tensor, ...]]:
    """Some of the LLM's 24 layers, with the memory encoder before the first and the motion prior after the last."""

    def network(weights: dict[str, Tensor], *inputs: Tensor) -> tuple[Tensor, ...]:
        import torch

        if layers.start == 0:
            hidden, *events, prefix_mask, state = inputs
            conditions, earlier = torch.cat([prefix_mask, encode_motion_state(weights, state)], dim=1), ()
        else:
            hidden, conditions, *earlier = inputs
        # The first part reads its mask from the joined tensor too. Without that link the compiler gives the join an ELF
        # of its own.
        prefix_mask, state_features = conditions.split([PREFIX_TOKENS, STATE_FEATURES], dim=1)
        if layers.start == 0:
            hidden = add_memory(weights, hidden, prefix_mask, *events)

        rotary = rotary_embedding(prefix_angles())
        later_tokens = torch.full((PREFIX_TOKENS, PREFIX_TOKENS), CAUSAL_VALUE).tril(-1)[None, :, None]
        query_rotary = torch.cat([rotary] * LLM_QUERIES_PER_KEY, dim=3)
        query_mask = prefix_mask + torch.cat([later_tokens] * LLM_QUERIES_PER_KEY, dim=3)
        keys, values = list(earlier[::2]), list(earlier[1::2])
        for index in layers:
            layer = Layer(weights, f"{LLM}layers.{index}.")
            normalized = layer.rms_norm("input_layernorm", hidden)
            if index not in ATTENTION_LAYERS:
                hidden = hidden + delta_net(layer, normalized)
            else:
                key, value = layer.key_value(normalized, rotary)
                keys.append(key)
                values.append(value)
                if index == LAYERS - 1:
                    # Only the motion prior reads the last layer, and only at the history token.
                    position = history_token(prefix_mask)
                    hidden, normalized, query_rotary = (matmul(position, rows) for rows in (hidden, normalized, rotary))
                    query_mask = prefix_mask + matmul(position, later_tokens)
                hidden = hidden + layer.gated_attention(normalized, query_rotary, key, value, query_mask)
            hidden = hidden + layer.gated_mlp(layer.rms_norm("post_attention_layernorm", hidden))

        if layers.stop < LAYERS:
            shared = (conditions,) if layers.start == 0 else ()
            return hidden, *shared, *(tensor for pair in zip(keys, values, strict=True) for tensor in pair)
        motion = predict_motion(weights, Layer(weights, LLM).rms_norm("norm", hidden), state_features)
        # One join of all layers. A join for each earlier layer alone would become an ELF of its own.
        joined = torch.cat([tensor for pair in zip(keys, values, strict=True) for tensor in pair], dim=2)
        return *joined.split(2 * KEY_VALUE_HEADS, dim=2), *motion

    return network


def add_memory(
    weights: dict[str, Tensor],
    prefix_embeddings: Tensor,
    prefix_mask: Tensor,
    event_step_weights: Tensor,
    event_waypoints: Tensor,
    event_image_tokens: Tensor,
) -> Tensor:
    """Write six tokens for every event that the mask shows into the prefix.

    Each event's waypoints become one query, which reads the images at the event's start and end. The newest event has
    the last place, so the age of each place is a constant.
    """
    import torch
    from torch.nn import functional as F

    actions, reader = Layer(weights, MEMORY + "action_encoder."), Layer(weights, MEMORY + "cross_attn.")
    steps = event_waypoints
    for name in ("conv.0", "conv.2"):
        steps = F.gelu(F.conv2d(steps, actions[name + ".weight"][:, :, None], actions[name + ".bias"], padding=(0, 1)))
    query = actions.layer_norm("query_norm", actions.linear("head", matmul(event_step_weights, steps)), 1e-5)
    offsets = torch.cat([actions["token_offsets"].T[None, :, None]] * EVENTS, dim=2)
    tokens = torch.cat([query] * EVENT_TOKENS, dim=3) + offsets

    layer = Layer(weights, MEMORY + "cross_attn.layers.0.")
    weight, bias = (layer[f"attn.in_proj_{name}"].split(LLM_WIDTH) for name in ("weight", "bias"))
    images = layer.layer_norm("kv_norm", event_image_tokens, 1e-5)
    # Each event on its own row, with the tokens of its two images.
    key, value = (
        torch.cat(
            [
                projected[..., first : first + 2 * IMAGE_TOKENS]
                for first in range(0, EVENTS * IMAGE_TOKENS, IMAGE_TOKENS)
            ],
            2,
        )
        for projected in (linear(images, weight[1], bias[1]), linear(images, weight[2], bias[2]))
    )
    scale = MEMORY_HEAD_DIM**-0.5
    query = linear(layer.layer_norm("q_norm", tokens, 1e-5), weight[0] * scale, bias[0] * scale)
    attended = attention(*(split_heads(heads, MEMORY_HEAD_DIM) for heads in (query, key, value)))
    tokens = tokens + layer.linear("attn.out_proj", merge_heads(attended, EVENTS))
    widened = F.gelu(layer.linear("mlp.1", layer.layer_norm("mlp.0", tokens, 1e-5)))
    tokens = reader.layer_norm("out_norm", tokens + layer.linear("mlp.4", widened), 1e-5)

    ages = actions["age_embedding.weight"][:EVENTS].flip(0).repeat_interleave(EVENT_TOKENS, dim=0)
    memory = torch.cat(tokens.split(1, dim=2), dim=3) + ages.T[None, :, None]
    # The heading stands right before the oldest event, so an event's token is used if the one 4 places before it is.
    used = (prefix_mask[:, : EVENTS * EVENT_TOKENS] * (-1 / MASK_VALUE) + 1).permute(0, 3, 2, 1)
    heading, places, rest = prefix_embeddings.split(
        [HEADING_TOKENS, EVENTS * EVENT_TOKENS, PREFIX_TOKENS - MEMORY_TOKENS], dim=3
    )
    return torch.cat([heading, places + memory * used, rest], dim=3)


def history_token(prefix_mask: Tensor) -> Tensor:
    """[1, tokens, 1, 1]: one at the history token, zero elsewhere, found from the last token the mask shows."""
    import torch

    padded = torch.cat([prefix_mask, torch.full((1, 1, 1, 1), MASK_VALUE)], dim=1) / MASK_VALUE
    first = FIRST_INSTRUCTION_TOKEN + TOKENS_AFTER_HISTORY
    last = padded[:, first + 1 :] - padded[:, first:-1]
    before, after = torch.zeros(1, FIRST_INSTRUCTION_TOKEN, 1, 1), torch.zeros(1, TOKENS_AFTER_HISTORY, 1, 1)
    return torch.cat([before, last, after], dim=1)


def encode_motion_state(weights: dict[str, Tensor], state: Tensor) -> Tensor:
    from torch.nn import functional as F

    encoder = Layer(weights, MOTION + "prediction_head.state_encoder.")
    return F.silu(encoder.linear("0", state[:, :STATE_VALUES]))


def predict_motion(weights: dict[str, Tensor], history: Tensor, state_features: Tensor) -> tuple[Tensor, Tensor]:
    """How likely each motion template is, and the length and turn that would fit it to this flight."""
    from torch.nn import functional as F

    head = Layer(weights, MOTION + "prediction_head.")
    history = head.layer_norm("norm", history, MOTION_NORM_EPSILON)
    # The checkpoint puts 128 zeros for past actions between the two inputs.
    history_weight, _, state_weight = head["trunk.0.weight"].split([LLM_WIDTH, 128, STATE_FEATURES], dim=1)
    hidden = F.silu(linear(history, history_weight, head["trunk.0.bias"]) + linear(state_features, state_weight))
    hidden = F.silu(head.linear("trunk.2", hidden))
    logits = linear(hidden, head["classifier.weight"], head["classifier.bias"] + weights[MOTION + "logit_shift"])
    return logits, head.linear("regressor", hidden)


def action_expert(
    weights: dict[str, Tensor],
    state: Tensor,
    noisy_actions: Tensor,
    action_rotary: Tensor,
    first_keys_values: Tensor,
    prefix_mask: Tensor,
    *later_keys_values: Tensor,
) -> Tensor:
    """The one denoising step. The state and all 12 actions attend to the prefix and to each other."""
    import torch
    from torch.nn import functional as F

    expert = Layer(weights, EXPERT)
    # OpenFlyV2 joins the projected actions and the time embedding, then applies one linear layer to both. The time is
    # always 1 here, so its half is a constant.
    action_weight, time_weight = expert["action_time_mlp_in.weight"].split(EXPERT_WIDTH, dim=1)
    bias = expert["action_time_mlp_in.bias"] + time_weight @ time_embedding()
    actions = linear(
        noisy_actions,
        action_weight @ expert["action_in_proj.weight"],
        bias + action_weight @ expert["action_in_proj.bias"],
    )
    actions = expert.linear("action_time_mlp_out", F.silu(actions))
    hidden = torch.cat([expert.linear("state_proj", state[:, :STATE_VALUES]), actions], dim=3)

    mask = torch.cat([prefix_mask, torch.zeros(1, 1 + ACTION_HORIZON, 1, 1)], dim=1)
    prefix = iter((first_keys_values, *later_keys_values))
    for index in range(LAYERS):
        layer = Layer(weights, f"{EXPERT}layers.{index}.")
        normalized = layer.rms_norm("input_layernorm", hidden)
        if index not in ATTENTION_LAYERS:
            hidden = hidden + delta_net(layer, normalized)
        else:
            prefix_key_value = next(prefix).split(KEY_VALUE_HEADS, dim=2)
            joined = zip(prefix_key_value, layer.key_value(normalized, action_rotary), strict=True)
            key, value = (torch.cat(pair, dim=3) for pair in joined)
            hidden = hidden + layer.gated_attention(normalized, action_rotary, key, value, mask)
        hidden = hidden + layer.gated_mlp(layer.rms_norm("post_attention_layernorm", hidden))
    return expert.linear("action_out_proj", expert.rms_norm("norm", hidden)[..., 1:])


def time_embedding() -> Tensor:
    import torch

    periods = 4e-3 * 1000 ** torch.linspace(0, 1, EXPERT_WIDTH // 2, dtype=torch.float64)
    angles = 2 * math.pi / periods
    return torch.cat([angles.sin(), angles.cos()]).float()


class Layer:
    """The weights of one layer, and the operations that read them."""

    def __init__(self, weights: dict[str, Tensor], prefix: str) -> None:
        self.weights, self.prefix = weights, prefix

    def __getitem__(self, name: str) -> Tensor:
        return self.weights[self.prefix + name]

    def linear(self, name: str, hidden: Tensor) -> Tensor:
        return linear(hidden, self[name + ".weight"], self.weights.get(f"{self.prefix}{name}.bias"))

    def rms_norm(self, name: str, hidden: Tensor, scale: float = 1) -> Tensor:
        """Qwen3.5 stores each normalization's scale minus one."""
        return rms_norm(hidden, (1 + self[name + ".weight"]) * scale)

    def layer_norm(self, name: str, hidden: Tensor, epsilon: float = NORM_EPSILON) -> Tensor:
        from torch.nn import functional as F

        scale, shift = self[name + ".weight"], self[name + ".bias"]
        return F.layer_norm(hidden.permute(0, 2, 3, 1), scale.shape, scale, shift, epsilon).permute(0, 3, 1, 2)

    def key_value(self, hidden: Tensor, rotary: Tensor) -> tuple[Tensor, Tensor]:
        key = self.rms_norm("self_attn.k_norm", split_heads(self.linear("self_attn.k_proj", hidden), HEAD_DIM))
        return rotate(key, rotary), split_heads(self.linear("self_attn.v_proj", hidden), HEAD_DIM)

    def gated_attention(self, hidden: Tensor, rotary: Tensor, key: Tensor, value: Tensor, mask: Tensor) -> Tensor:
        """The query heads that share a key stand side by side on the token axis, so that no key or value is repeated.

        rotary and mask hold one value for each of these tokens, or one for all.
        """
        # Each head's rows hold its query, then its gate. Order the heads as the first one of every key, then the
        # second one of every key, and so on.
        heads = self["self_attn.q_proj.weight"].unflatten(0, (KEY_VALUE_HEADS, -1, 2, HEAD_DIM))
        query_weight, gate_weight = (half.flatten(0, 2) for half in heads.transpose(0, 1).unbind(2))
        output_heads = self["self_attn.o_proj.weight"].T.unflatten(0, (KEY_VALUE_HEADS, -1, HEAD_DIM))
        queries_per_key = heads.shape[1]

        query = join(linear(hidden, query_weight).chunk(queries_per_key, dim=1), dim=3)
        # The scale of the query's normalization holds the division by sqrt(HEAD_DIM).
        query = self.rms_norm("self_attn.q_norm", split_heads(query, HEAD_DIM), HEAD_DIM**-0.5)
        attended = merge_heads(attention(rotate(query, rotary), key, value, mask))
        attended = join(attended.chunk(queries_per_key, dim=3), dim=1)
        return linear(attended * linear(hidden, gate_weight).sigmoid(), output_heads.transpose(0, 1).flatten(0, 2).T)

    def gated_mlp(self, hidden: Tensor) -> Tensor:
        from torch.nn import functional as F

        gate = F.silu(self.linear("mlp.gate_proj", hidden))
        return self.linear("mlp.down_proj", gate * self.linear("mlp.up_proj", hidden))


def delta_net(layer: Layer, hidden: Tensor) -> Tensor:
    """Qwen3.5's Gated DeltaNet from an empty state. Unused tokens hold zeros, so it needs no mask."""
    import torch
    from torch.nn import functional as F

    tokens, width = hidden.shape[3], DELTA_HEADS * DELTA_HEAD_DIM
    if tokens < CHUNK:
        # Later tokens change nothing, so zeros fill a short input up to a size that halves evenly.
        padding = 2 ** math.ceil(math.log2(tokens)) - tokens
        hidden = torch.cat([hidden, torch.zeros(1, hidden.shape[1], 1, padding)], dim=3)
    heads = []
    weights, kernels = (layer[f"linear_attn.{name}.weight"].split(width) for name in ("in_proj_qkv", "conv1d"))
    for weight, kernel in zip(weights, kernels, strict=True):
        # Each channel joins its last four tokens.
        projected = F.pad(linear(hidden, weight), (kernel.shape[2] - 1, 0))
        heads.append(split_heads(F.silu(F.conv2d(projected, kernel[:, :, None], groups=width)), DELTA_HEAD_DIM))
    query, key, value = heads
    # Unit length, with the query's division by sqrt(DELTA_HEAD_DIM) in its scale.
    ones, epsilon = torch.ones(DELTA_HEAD_DIM), NORM_EPSILON / DELTA_HEAD_DIM
    query, key = (rms_norm(query, ones / DELTA_HEAD_DIM, epsilon), rms_norm(key, ones * DELTA_HEAD_DIM**-0.5, epsilon))

    # One value for each head and token: how much of a token the state takes in, and the log of what it keeps.
    write = layer.linear("linear_attn.in_proj_b", hidden).sigmoid().permute(0, 2, 1, 3)
    rate = linear(hidden, layer["linear_attn.in_proj_a.weight"], layer["linear_attn.dt_bias"])
    keep = F.softplus(rate).permute(0, 2, 1, 3) * -layer["linear_attn.A_log"].exp().reshape(1, 1, -1, 1)

    recalled = rms_norm(gated_delta(query, key, value, write, keep), layer["linear_attn.norm.weight"])
    gate = split_heads(F.silu(layer.linear("linear_attn.in_proj_z", hidden)), DELTA_HEAD_DIM)
    return layer.linear("linear_attn.out_proj", merge_heads(recalled * gate)[..., :tokens])


def gated_delta(query: Tensor, key: Tensor, value: Tensor, write: Tensor, keep: Tensor) -> Tensor:
    """What each token recalls from its head's state S, without a loop over the tokens.

    Token t changes the state and reads it:

        S = exp(keep_t) S
        u_t = write_t (value_t - key_t S)
        S = S + key_t u_t
        recalled_t = query_t S

    The corrections u_t depend on each other only through earlier tokens, so all u of a chunk of tokens solve
    (I - A) u = b, with a strictly lower triangular A. This solves every chunk at once, as if its state began empty,
    where b_t = write_t value_t. carry_state() then adds what the chunks before it left.
    """
    import torch

    size = min(CHUNK, key.shape[3])
    # Every chunk becomes more heads.
    query, key, value, write, keep = (
        torch.cat(rows.split(size, dim=3), dim=2) for rows in (query, key, value, write, keep)
    )

    def constant(matrix: Tensor) -> Tensor:
        """[rows, columns] for every head, as [1, columns, heads, rows]."""
        return torch.stack([matrix.T] * key.shape[2], dim=1)[None]

    through, before = torch.ones(size, size).tril(), torch.ones(size, size).tril(-1)
    # What is left of the state before the chunk at each token, and of each token at the chunk's end.
    kept, left = matmul(constant(torch.cat([through, through.T])), keep).exp().split(size, dim=3)
    # What is left at one token of an earlier one.
    decay = matmul(constant(through), constant(before) * keep).exp()
    overlap = matmul_transposed(torch.cat([query, key], dim=3), key)
    recall, interference = overlap.split(size, dim=3)
    recall = recall * (decay * constant(through))
    inverse = inverse_unit_triangular(interference * -write * (decay * constant(before)))
    corrections = matmul(inverse, value * write)
    if key.shape[2] == DELTA_HEADS:
        return matmul(recall, corrections)

    readers = torch.cat([matmul(inverse, key * (write * kept)), query * kept], dim=3)
    after = torch.cat([left[..., 1:], torch.ones(1, 1, key.shape[2], 1)], dim=3)
    return carry_state(recall, corrections, readers, key, after, left[..., :1])


def carry_state(
    recall: Tensor, corrections: Tensor, readers: Tensor, key: Tensor, after: Tensor, whole: Tensor
) -> Tensor:
    """What each token recalls once every chunk starts from the state S that the chunk before it left.

    For the tokens of one chunk, in matrices with one row for each token:

        known, read = readers S            what the corrections and the queries take from S
        u = corrections - known
        recalled = read + recall u
        S = whole S + key^T (after u)      the decays to the chunk's end, from its start and from each token
    """
    import torch

    size = key.shape[3]
    split = [rows.split(DELTA_HEADS, dim=2) for rows in (recall, corrections, readers, key, after, whole)]
    state, recalled = None, []
    for recall, correction, reader, key, after, whole in zip(*split, strict=True):
        if state is None:
            recalled.append(matmul(recall, correction))
            state = transposed_matmul(correction * after, key)
        else:
            known, read = matmul_transposed(reader, state).split(size, dim=3)
            correction = correction - known
            recalled.append(read + matmul(recall, correction))
            state = state * whole + transposed_matmul(correction * after, key)
    return torch.cat(recalled, dim=3)


def inverse_unit_triangular(strict: Tensor) -> Tensor:
    """(I - strict)^-1 for each head's strictly lower triangular matrix [1, columns, heads, rows]."""
    import torch

    size, heads = strict.shape[3], strict.shape[2]
    if size == 4:
        # strict^4 is zero, so the series I + strict + strict^2 + strict^3 is exact.
        identity = torch.stack([torch.eye(size)] * heads, dim=1)[None]
        return matmul(matmul(strict, strict) + identity, strict + identity)

    half = size // 2
    upper, lower = strict.split(half, dim=3)
    (first, _), (corner, second) = upper.split(half, dim=1), lower.split(half, dim=1)
    first, second = inverse_unit_triangular(torch.cat([first, second], dim=2)).split(heads, dim=2)
    corner = matmul(second, matmul(corner, first))
    return torch.cat([torch.cat([first, torch.zeros_like(first)], 1), torch.cat([corner, second], 1)], dim=3)


# Matrices are [1, columns, heads, rows], as tokens are. n batch, h head.


def matmul(first: Tensor, second: Tensor) -> Tensor:
    import torch

    return torch.einsum("nchw,nqhc->nqhw", first, second)


def matmul_transposed(first: Tensor, second: Tensor) -> Tensor:
    """first times the transpose of second."""
    import torch

    return torch.einsum("nchw,nchq->nqhw", first, second)


def transposed_matmul(first: Tensor, second: Tensor) -> Tensor:
    """The transpose of second times first, with first's columns as columns."""
    import torch

    return torch.einsum("nchw,nqhw->nqhc", first, second)


def attention(query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None = None) -> Tensor:
    """Attention with its softmax over the channel axis."""
    scores = matmul_transposed(query, key)
    if mask is not None:
        scores = scores + mask
    return matmul(scores.softmax(dim=1), value)


def linear(hidden: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    from torch.nn import functional as F

    return F.conv2d(hidden, weight[:, :, None, None], bias)


def tanh_gelu(hidden: Tensor) -> Tensor:
    """The checkpoint's tanh GELU, exactly, written with the sigmoid the MLA runs."""
    scale = 2 * math.sqrt(2 / math.pi)
    return hidden * (hidden * (hidden * hidden * (0.044715 * scale) + scale)).sigmoid()


def split_heads(hidden: Tensor, head_dim: int) -> Tensor:
    """[1, heads * head_dim, rows, tokens] to [1, head_dim, heads * rows, tokens]."""
    import torch

    return torch.cat(hidden.split(head_dim, dim=1), dim=2)


def join(tensors: Sequence[Tensor], dim: int) -> Tensor:
    import torch

    return torch.cat(tensors, dim=dim) if len(tensors) > 1 else tensors[0]


def merge_heads(heads: Tensor, rows: int = 1) -> Tensor:
    import torch

    return torch.cat(heads.split(rows, dim=2), dim=1)


def rms_norm(hidden: Tensor, scale: Tensor, epsilon: float = NORM_EPSILON) -> Tensor:
    """In the one form the compiler recognizes as RMSNorm, which needs a constant scale for each channel."""
    import torch

    root = torch.sqrt((hidden * hidden).mean(1, keepdim=True) + epsilon)
    return hidden / root * scale.reshape(1, -1, 1, 1)


def rotary_frequencies(size: int, base: float) -> Tensor:
    import torch

    return base ** (-torch.arange(0, size, 2, dtype=torch.float64) / size)


def rotary_embedding(angles: Tensor) -> Tensor:
    """[1, 2 * angles, 1, tokens]: the cosines, then the sines, of [angles, tokens]."""
    import torch

    return torch.cat([angles.cos(), angles.sin()]).float()[None, :, None]


def prefix_angles() -> Tensor:
    """[ROTARY_DIM / 2, tokens]. Angles take turns between a token's place in time, its image row and its column."""
    import torch

    first = MEMORY_TOKENS + SYSTEM_TOKENS
    rows, columns = torch.meshgrid(torch.arange(TOKEN_ROWS), torch.arange(TOKEN_COLUMNS), indexing="ij")
    image = torch.stack([torch.zeros_like(rows), rows, columns]).reshape(3, -1) + first
    # The text after an image continues after its longer side.
    text = torch.arange(PREFIX_TOKENS - FIRST_INSTRUCTION_TOKEN) + first + max(TOKEN_ROWS, TOKEN_COLUMNS)
    positions = torch.cat([torch.arange(first).expand(3, -1), image, text.expand(3, -1)], dim=1)
    frequencies = rotary_frequencies(ROTARY_DIM, ROTARY_BASE)
    return frequencies[:, None] * positions[torch.arange(len(frequencies)) % 3]


def rotate(heads: Tensor, rotary: Tensor) -> Tensor:
    """Rotate as many of each head's first values as rotary holds."""
    import torch

    size = rotary.shape[1] // 2
    first, second, *rest = heads.split([size, size, heads.shape[1] - 2 * size], dim=1)
    cosine, sine = rotary.split(size, dim=1)
    rotated = [first * cosine - second * sine, second * cosine + first * sine]
    return torch.cat(rotated + [values for values in rest if values.shape[1]], dim=1)
