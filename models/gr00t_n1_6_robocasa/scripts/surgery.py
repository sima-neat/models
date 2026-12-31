"""Rebuild GR00T N1.6's vision encoder, LLM and action expert as 4D convolutions and export them for convert.py."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import fold_constants, validate_export
from utils.surgery_helpers import save_export

if TYPE_CHECKING:
    from torch import Tensor

CAMERAS, IMAGE_SIZE, PATCH_SIZE = 3, 252, 14
PATCHES_PER_SIDE = IMAGE_SIZE // PATCH_SIZE
PATCHES = PATCHES_PER_SIDE**2
# The projector joins 2 x 2 patches into one image token.
MERGE = 2
IMAGE_TOKENS = PATCHES // MERGE**2
PADDED_PROMPT_TOKENS = 89
# What the prompt writes before, between and after the cameras' image tokens.
MARKERS = ("<image 1><img>", "</img><image 2><img>", "</img><image 3><img>", "</img><|im_end|>\n")
MARKER_TOKENS = 23
# The text is the padded prompt and the markers. The mask covers it and has a last axis that is a multiple of 16.
PADDED_TEXT_TOKENS = PADDED_PROMPT_TOKENS + MARKER_TOKENS
TOKENS = PADDED_TEXT_TOKENS + CAMERAS * IMAGE_TOKENS
DENOISING_STEPS, ACTION_HORIZON, PADDED_VALUES = 4, 50, 128

VISION_WIDTH, VISION_HEADS, VISION_HEAD_DIM = 1152, 16, 72
# The MLA splits heads much faster when their channels are a multiple of 16, so each head gets 8 channels of zeros.
PADDED_HEAD_DIM = 80
LLM_WIDTH, LLM_HEADS, KEY_VALUE_HEADS, HEAD_DIM = 2048, 16, 8, 128
EXPERT_WIDTH, EXPERT_HEADS, EXPERT_HEAD_DIM = 1536, 32, 48
VISION_LAYERS, LLM_LAYERS, EXPERT_LAYERS = 27, 16, 32
ROTARY_BASE = 1_000_000
# Added to the attention scores of tokens a query must not read. BF16 rounds float32's minimum to minus infinity.
MASK_VALUE = -10_000.0
# A scale and a shift for every action expert layer and for the output, then one bias for the actions.
MODULATIONS = 2 * EXPERT_LAYERS + 3
# RoboCasa's Panda arm in embodiment_id.json, which selects the weights that read the state and the actions.
EMBODIMENT = 13

IMAGE_TOKENS_SHAPE = [1, IMAGE_TOKENS, LLM_WIDTH]
TEXT_MASK = {"text_mask": [1, 1, PADDED_TEXT_TOKENS]}
VELOCITY_SHAPE = [1, ACTION_HORIZON, PADDED_VALUES]
# Layers 0, 4, 8, ... of the action expert attend to the text and layers 2, 6, 10, ... to the images. The LLM returns
# their keys and values, because no denoising step changes them. One tensor holds those of two layers.
KEY_VALUE_LAYERS = {
    f"{'image' if layer % 4 else 'text'}_keys_values_{layer}": (layer, layer + 4)
    for layer in range(EXPERT_LAYERS)
    if layer % 8 in (0, 2)
}
KEYS_VALUES = {
    name: [1, EXPERT_HEAD_DIM, 4 * EXPERT_HEADS, PADDED_TEXT_TOKENS if "text" in name else CAMERAS * IMAGE_TOKENS]
    for name in KEY_VALUE_LAYERS
}
# Each component's inputs and outputs, in order. The MLA reads the inputs in the order in which the layers first use
# them, and inference.py passes them by position, so both use this order.
INPUTS = {
    "vision": {"image": [1, 3, IMAGE_SIZE, IMAGE_SIZE]},
    "llm": {
        "text_embeddings": [1, PADDED_PROMPT_TOKENS, LLM_WIDTH],
        **{f"image_tokens_{camera}": IMAGE_TOKENS_SHAPE for camera in range(CAMERAS)},
        **TEXT_MASK,
    },
    "action_expert": {
        "state": [1, 1, PADDED_VALUES],
        "noisy_actions": VELOCITY_SHAPE,
        "step_modulation": [1, MODULATIONS, EXPERT_WIDTH],
        # Layer 0 reads the mask right after its keys and values.
        "text_keys_values_0": KEYS_VALUES["text_keys_values_0"],
        **TEXT_MASK,
        **KEYS_VALUES,
    },
}
OUTPUTS = {
    "vision": {"image_tokens": IMAGE_TOKENS_SHAPE},
    "llm": KEYS_VALUES,
    "action_expert": {"velocity": VELOCITY_SHAPE},
}
COMPONENTS = tuple(INPUTS)
# The layers of each part. All layers of vision or of the LLM in one part would take hours to compile. The action expert
# is one part, because Neat gives a package's inputs to the first part only.
PARTS = {
    "vision": (range(0, 7), range(7, 14), range(14, 21), range(21, VISION_LAYERS)),
    "llm": (range(0, 4), range(4, 8), range(8, 12), range(12, LLM_LAYERS)),
    "action_expert": (range(EXPERT_LAYERS),),
}
# What a part computes for the next one. Every part of the LLM reads the text mask, so the first one also returns it, as
# a row after its hidden tokens.
HIDDEN_SHAPES = {"vision": [1, PATCHES, VISION_WIDTH], "llm": [1, TOKENS, LLM_WIDTH]}
JOINED_ROWS = {"joined_rows": [1, TOKENS + 1, LLM_WIDTH]}
# An ONNX file holds at most 2 GB, so the action expert keeps its weights in a file beside its graph.
EXPERT_WEIGHTS = "action_expert_0.onnx.ext"

# The backbone's folder in NVIDIA's repository, which holds the tokenizer.
TOKENIZER = "Eagle-Block2A-2B-v2"
VISION = "backbone.model.vision_model.vision_model."
PROJECTOR = "backbone.model.mlp1."
LLM = "backbone.model.language_model.model."
ACTION_HEAD = "action_head."
EXPERT = f"{ACTION_HEAD}model."


def graph_name(component: str, layers: range) -> str:
    return f"{component}_{PARTS[component].index(layers)}.onnx"


def part_interface(component: str, layers: range) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """The inputs and outputs of the graph with these layers of a component."""
    first, last = PARTS[component][0], PARTS[component][-1]

    def handover(layer: int) -> dict[str, list[int]]:
        if component == "llm" and layer == first.stop:
            return JOINED_ROWS
        return {f"hidden_{layer}": HIDDEN_SHAPES[component]}

    shared = JOINED_ROWS if component == "llm" else {}
    inputs = INPUTS[component] if layers == first else shared | handover(layers.start)
    outputs = OUTPUTS[component] if layers == last else handover(layers.stop)
    return inputs, outputs


def prepare_model(source: Path, output_dir: Path) -> list[Path]:
    """Export every part of the original checkpoint, in the order the packages run them."""
    weights = load_weights(source)
    networks = {"vision": vision, "llm": partial(llm, marker_tokens=marker_tokens(source))}
    graphs = []
    for component, network in networks.items():
        for layers in PARTS[component]:
            path = output_dir / graph_name(component, layers)
            inputs, outputs = part_interface(component, layers)
            export_network(partial(network, weights, layers), inputs, outputs, path)
            fold_constants(path)
            validate_export(path, inputs, outputs, forbidden_ops=("Shape", "Constant", "Expand"))
            graphs.append(path)

    path = output_dir / graph_name("action_expert", *PARTS["action_expert"])
    # Above 2 GB torch writes each weight to its own file beside the graph, so it gets a directory of its own.
    with tempfile.TemporaryDirectory(dir=output_dir) as temporary:
        exported = Path(temporary) / path.name
        export_network(partial(action_expert, weights), INPUTS["action_expert"], OUTPUTS["action_expert"], exported)
        save_export(exported, path, EXPERT_WEIGHTS)
    return [*graphs, path]


def export_network(
    function: Callable[..., Any], inputs: dict[str, list[int]], outputs: dict[str, list[int]], path: Path
) -> None:
    import torch

    class Network(torch.nn.Module):
        def forward(self, *tensors: Tensor) -> Any:
            return function(*tensors)

    with torch.no_grad():
        torch.onnx.export(
            Network().eval(),
            tuple(torch.zeros(shape) for shape in inputs.values()),
            str(path),
            input_names=list(inputs),
            output_names=list(outputs),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )


def load_weights(source: Path) -> dict[str, Tensor]:
    """The checkpoint's tensors by name, in float32. source is the first of its files."""
    from safetensors.torch import load_file

    files = source.parent.glob("model-*.safetensors")
    return {name: tensor.float() for file in files for name, tensor in load_file(file).items()}


def load_tokenizer(source: Path) -> Any:
    """The backbone's vocabulary, merges and added tokens in one tokenizers.Tokenizer."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(source.parent / TOKENIZER, local_files_only=True).backend_tokenizer


def marker_tokens(source: Path) -> list[list[int]]:
    tokenizer = load_tokenizer(source)
    return [tokenizer.encode(marker, add_special_tokens=False).ids for marker in MARKERS]


# Each network below takes and returns [1, tokens, channels] tensors and works on [1, channels, 1, tokens], so every
# projection is a 1 x 1 convolution and the MLA needs no transpose.


def vision(weights: dict[str, Tensor], layers: range, hidden: Tensor) -> Tensor:
    """SigLIP 2's encoder and Eagle's projector. The first part reads the normalized image."""
    from torch.nn import functional as F

    if layers.start == 0:
        name = f"{VISION}embeddings.patch_embedding."
        # Upstream flattens each patch with its three colors last.
        kernel = weights[name + "weight"].reshape(VISION_WIDTH, PATCH_SIZE, PATCH_SIZE, 3).permute(0, 3, 1, 2)
        hidden = F.conv2d(hidden, kernel, weights[name + "bias"], stride=PATCH_SIZE)
        hidden = (hidden + position_embeddings(weights)).reshape(1, VISION_WIDTH, 1, PATCHES)
    else:
        hidden = channels_first(hidden)

    for index in layers:
        prefix = f"{VISION}encoder.layers.{index}."
        layer = Layer(pad_heads(weights, f"{prefix}self_attn."), prefix)
        normalized = layer_norm(hidden, 1e-6, layer["layer_norm1.weight"], layer["layer_norm1.bias"])
        query, key, value = layer.linears(
            [f"self_attn.{name}_proj" for name in "qkv"], normalized, [VISION_HEAD_DIM**-0.5, 1, 1]
        )
        attended = attention(*(split_heads(tensor, PADDED_HEAD_DIM) for tensor in (query, key, value)))
        hidden = hidden + layer.linear_over_heads("self_attn.out_proj", attended)
        normalized = layer_norm(hidden, 1e-6, layer["layer_norm2.weight"], layer["layer_norm2.bias"])
        hidden = hidden + layer.linear("mlp.fc2", tanh_gelu(layer.linear("mlp.fc1", normalized)))
    if layers.stop < VISION_LAYERS:
        return channels_last(hidden)

    norm = Layer(weights, f"{VISION}post_layernorm.")
    return channels_last(projector(weights, layer_norm(hidden, 1e-6, norm["weight"], norm["bias"])))


def pad_heads(weights: dict[str, Tensor], prefix: str) -> dict[str, Tensor]:
    """The weights with zeros for the added channels of one attention's heads, which change no score and no output."""
    import torch

    def padded(rows: Tensor) -> Tensor:
        zeros = torch.zeros(VISION_HEADS, PADDED_HEAD_DIM - VISION_HEAD_DIM, *rows.shape[1:])
        return torch.cat([rows.unflatten(0, (VISION_HEADS, VISION_HEAD_DIM)), zeros], dim=1).flatten(0, 1)

    projections = [f"{prefix}{name}_proj.{kind}" for name in "qkv" for kind in ("weight", "bias")]
    output = f"{prefix}out_proj.weight"
    return weights | {name: padded(weights[name]) for name in projections} | {output: padded(weights[output].T).T}


def position_embeddings(weights: dict[str, Tensor]) -> Tensor:
    """The learned 16 x 16 grid, resized to this image's patches as upstream does."""
    from torch.nn import functional as F

    grid = weights[f"{VISION}embeddings.position_embedding.weight"]
    side = math.isqrt(len(grid))
    grid = grid.T.reshape(1, VISION_WIDTH, side, side)
    size = (PATCHES_PER_SIDE, PATCHES_PER_SIDE)
    # Upstream also sets antialias, which changes nothing when the grid grows and has no ONNX operator.
    return F.interpolate(grid, size, mode="bilinear", align_corners=False)


def projector(weights: dict[str, Tensor], hidden: Tensor) -> Tensor:
    """Stack 2 x 2 patches into one vector, then apply the projector's normalization and two linear layers."""
    import torch
    from torch.nn import functional as F

    layer = Layer(weights, PROJECTOR)
    # With channels last, a reshape joins neighbors in a row. Exchanging rows and columns between two reshapes joins
    # the rows as well, and needs no more than four dimensions.
    half = PATCHES_PER_SIDE // MERGE
    hidden = hidden.permute(0, 2, 3, 1).reshape(1, PATCHES_PER_SIDE, half, MERGE * VISION_WIDTH).permute(0, 2, 1, 3)
    hidden = hidden.reshape(1, half, half, MERGE**2 * VISION_WIDTH).permute(0, 2, 1, 3)
    hidden = hidden.reshape(1, 1, IMAGE_TOKENS, MERGE**2 * VISION_WIDTH).permute(0, 3, 1, 2)
    # Upstream interleaves the four patches channel by channel. Here they follow each other, so the weights do too.
    order = torch.arange(MERGE**2 * VISION_WIDTH).reshape(VISION_WIDTH, MERGE**2).T.flatten()
    hidden = layer_norm(hidden, 1e-5, layer["0.weight"][order], layer["0.bias"][order])
    hidden = F.gelu(linear(hidden, layer["1.weight"][:, order], layer["1.bias"]))
    return layer.linear("3", hidden)


def llm(
    weights: dict[str, Tensor], layers: range, *inputs: Tensor, marker_tokens: list[list[int]]
) -> Tensor | tuple[Tensor, ...]:
    """The first 16 layers of Qwen3, then the keys and values that the action expert reads."""
    import torch

    if layers.start == 0:
        text_embeddings, *image_tokens, text_mask = map(channels_first, inputs)
        token_embeddings = weights[f"{LLM}embed_tokens.weight"]
        *before_images, end = (channels_first(token_embeddings[tokens][None]) for tokens in marker_tokens)
        rows = [text_embeddings]
        for before, image in zip(before_images, image_tokens, strict=True):
            rows += [before, image]
        hidden = torch.cat([*rows, end], dim=3)
    else:
        hidden, text_mask = split_rows(*inputs)

    # Every token reads itself and earlier tokens, except the padding in front of the prompt.
    padding = torch.cat(
        [text_mask[:, :PADDED_PROMPT_TOKENS], torch.zeros(1, TOKENS - PADDED_PROMPT_TOKENS, 1, 1)], dim=1
    )
    # Rows are keys and columns are queries.
    later_tokens = torch.full((TOKENS, TOKENS), MASK_VALUE).tril(-1)
    mask = padding + later_tokens.reshape(1, TOKENS, 1, TOKENS)
    cosine, sine = rotary_embedding(TOKENS)

    for index in layers:
        layer = Layer(weights, f"{LLM}layers.{index}.")
        normalized = rms_norm(hidden, layer["input_layernorm.weight"])
        projected = layer.linears([f"self_attn.{name}_proj" for name in "qkv"], normalized)
        query, key, value = (split_heads(tensor, HEAD_DIM) for tensor in projected)
        # The norm fixes the queries' size, so attention's division by sqrt(HEAD_DIM) goes into its scale.
        query = rotate(rms_norm(query, layer["self_attn.q_norm.weight"] * HEAD_DIM**-0.5), cosine, sine)
        key = rotate(rms_norm(key, layer["self_attn.k_norm.weight"]), cosine, sine)
        hidden = hidden + layer.linear_over_heads("self_attn.o_proj", attention(query, key, value, mask))
        normalized = rms_norm(hidden, layer["post_attention_layernorm.weight"])
        # Joined like the query, key and value, these two wide layers would need twice the MLA time.
        gate, up = (layer.linear(f"mlp.{name}_proj", normalized) for name in ("gate", "up"))
        hidden = hidden + layer.linear("mlp.down_proj", torch.nn.functional.silu(gate) * up)
    if layers.start == 0:
        return join_rows(hidden, text_mask)
    if layers.stop < LLM_LAYERS:
        return channels_last(hidden)

    norm = Layer(weights, f"{ACTION_HEAD}vlln.")
    hidden = layer_norm(rms_norm(hidden, weights[f"{LLM}norm.weight"]), 1e-5, norm["weight"], norm["bias"])
    lengths = [PADDED_PROMPT_TOKENS + len(marker_tokens[0])]
    for tokens in marker_tokens[1:]:
        lengths += [IMAGE_TOKENS, len(tokens)]
    text_and_images = hidden.split(lengths, dim=3)
    images, text = (torch.cat(rows, dim=3) for rows in (text_and_images[1::2], text_and_images[::2]))
    return tuple(
        keys_values(weights, pair, text if "text" in name else images) for name, pair in KEY_VALUE_LAYERS.items()
    )


def keys_values(weights: dict[str, Tensor], layers: tuple[int, ...], context: Tensor) -> Tensor:
    """Each of these action expert layers' key heads and value heads, [1, head_dim, heads, tokens] in total."""
    import torch

    heads = []
    for index in layers:
        layer = Layer(weights, f"{EXPERT}transformer_blocks.{index}.")
        # One convolution per layer takes less MLA time than one per projection or one for both layers.
        heads += [split_heads(rows, EXPERT_HEAD_DIM) for rows in layer.linears(["attn1.to_k", "attn1.to_v"], context)]
    return torch.cat(heads, dim=2)


def action_expert(weights: dict[str, Tensor], *inputs: Tensor) -> Tensor:
    """One denoising step. Odd layers attend to the state and actions, even ones to the text or the images in turn."""
    import torch

    tensors = dict(zip(INPUTS["action_expert"], inputs, strict=True))
    modulation = channels_first(tensors["step_modulation"]).split(1, dim=3)
    text_mask = channels_first(tensors["text_mask"])
    context = {}
    for name, (first, second) in KEY_VALUE_LAYERS.items():
        heads = tensors[name].split(EXPERT_HEADS, dim=2)
        context |= {first: heads[:2], second: heads[2:]}

    state = encode_state(weights, channels_first(tensors["state"]))
    actions = encode_actions(weights, channels_first(tensors["noisy_actions"]), modulation[-1])
    hidden = torch.cat([state, actions], dim=3)
    for index in range(EXPERT_LAYERS):
        layer = Layer(weights, f"{EXPERT}transformer_blocks.{index}.")
        normalized = modulate(layer_norm(hidden, 1e-5), modulation, index)
        query = split_heads(layer.linear("attn1.to_q", normalized, EXPERT_HEAD_DIM**-0.5), EXPERT_HEAD_DIM)
        if index in context:
            key, value = context[index]
        else:
            # With so few tokens, one convolution each takes less MLA time than a joined one.
            key, value = (split_heads(layer.linear(f"attn1.to_{name}", normalized), EXPERT_HEAD_DIM) for name in "kv")
        attended = attention(query, key, value, None if index % 4 else text_mask)
        hidden = hidden + layer.linear_over_heads("attn1.to_out.0", attended)
        hidden = hidden + layer.linear("ff.net.2", tanh_gelu(layer.linear("ff.net.0.proj", layer_norm(hidden, 1e-5))))

    # Only the actions have a velocity.
    hidden = modulate(layer_norm(hidden[:, :, :, 1:], 1e-6), modulation, EXPERT_LAYERS)
    (first, first_bias), (second, second_bias) = embodiment_weights(weights, "action_decoder", ("layer1", "layer2"))
    output = Layer(weights, f"{EXPERT}proj_out_2.")
    # Two linear layers in a row are one.
    hidden = linear(hidden, first @ output["weight"], first @ output["bias"] + first_bias)
    return channels_last(linear(hidden.relu(), second, second_bias))


def encode_state(weights: dict[str, Tensor], state: Tensor) -> Tensor:
    (first, first_bias), (second, second_bias) = embodiment_weights(weights, "state_encoder", ("layer1", "layer2"))
    return linear(linear(state, first, first_bias).relu(), second, second_bias)


def encode_actions(weights: dict[str, Tensor], noisy_actions: Tensor, step_bias: Tensor) -> Tensor:
    """Upstream applies one linear layer to the projected actions and the time. step_bias holds the time's part."""
    from torch.nn import functional as F

    (first, _), (joined, _), (last, last_bias) = embodiment_weights(weights, "action_encoder", ("W1", "W2", "W3"))
    hidden = F.silu(linear(noisy_actions, joined[:, :EXPERT_WIDTH] @ first) + step_bias)
    positions = weights[f"{ACTION_HEAD}position_embedding.weight"][None, :ACTION_HORIZON]
    return linear(hidden, last, last_bias) + channels_first(positions)


def step_modulation(weights: dict[str, Tensor]) -> Tensor:
    """[steps, 1, MODULATIONS, EXPERT_WIDTH]: all that the action expert derives from the time of a denoising step."""
    import torch
    from torch.nn import functional as F

    steps = torch.arange(DENOISING_STEPS)[:, None] * 1000 // DENOISING_STEPS
    embedder = Layer(weights, f"{EXPERT}timestep_encoder.timestep_embedder.")

    frequencies = torch.exp(-math.log(10_000) * torch.arange(128) / 127)
    waves = torch.cat([(steps * frequencies).cos(), (steps * frequencies).sin()], dim=1)
    time = F.linear(waves, embedder["linear_1.weight"], embedder["linear_1.bias"])
    time = F.silu(F.linear(F.silu(time), embedder["linear_2.weight"], embedder["linear_2.bias"]))

    rows = []
    for index in range(EXPERT_LAYERS):
        norm = Layer(weights, f"{EXPERT}transformer_blocks.{index}.norm1.linear.")
        scale, shift = F.linear(time, norm["weight"], norm["bias"]).chunk(2, dim=1)
        rows += [1 + scale, shift]
    output = Layer(weights, f"{EXPERT}proj_out_1.")
    # Unlike the layers, the output has its shift first.
    shift, scale = F.linear(time, output["weight"], output["bias"]).chunk(2, dim=1)
    rows += [1 + scale, shift]

    half = EXPERT_WIDTH // 2
    frequencies = torch.exp(-math.log(10_000) * torch.arange(half) / half)
    waves = torch.cat([(steps * frequencies).sin(), (steps * frequencies).cos()], dim=1)
    (_, first_bias), (joined, joined_bias) = embodiment_weights(weights, "action_encoder", ("W1", "W2"))
    rows.append(F.linear(waves, joined[:, EXPERT_WIDTH:], joined[:, :EXPERT_WIDTH] @ first_bias + joined_bias))
    return torch.stack(rows, dim=1)[:, None]


def embodiment_weights(weights: dict[str, Tensor], module: str, layers: tuple[str, ...]) -> list[tuple[Tensor, Tensor]]:
    """The weight, output channels first, and bias of each layer for this robot."""
    names = [f"{ACTION_HEAD}{module}.{layer}." for layer in layers]
    return [(weights[name + "W"][EMBODIMENT].T, weights[name + "b"][EMBODIMENT]) for name in names]


class Layer:
    """The weights of one transformer layer."""

    def __init__(self, weights: dict[str, Tensor], prefix: str) -> None:
        self.weights, self.prefix = weights, prefix

    def __getitem__(self, name: str) -> Tensor:
        return self.weights[self.prefix + name]

    def linear(self, name: str, hidden: Tensor, scale: float = 1) -> Tensor:
        return self.linears([name], hidden, [scale])[0]

    def linears(self, names: list[str], hidden: Tensor, scales: Sequence[float] | None = None) -> tuple[Tensor, ...]:
        """Several linear layers of the same input as one convolution."""
        import torch

        scales = scales or [1] * len(names)
        weights = [self[name + ".weight"] * scale for name, scale in zip(names, scales, strict=True)]
        bias = None
        if f"{self.prefix}{names[0]}.bias" in self.weights:
            bias = torch.cat([self[name + ".bias"] * scale for name, scale in zip(names, scales, strict=True)])
        return linear(hidden, torch.cat(weights), bias).split([len(weight) for weight in weights], dim=1)

    def linear_over_heads(self, name: str, heads: Tensor) -> Tensor:
        """A linear layer of [1, head_dim, heads, tokens]. One convolution over all heads saves joining them first."""
        from torch.nn import functional as F

        # Integers, because the export would otherwise trace the sizes and reshape the weight in every run.
        _, head_dim, count, _ = map(int, heads.shape)
        weight = self[name + ".weight"].unflatten(1, (count, head_dim)).transpose(1, 2)
        return F.conv2d(heads, weight.unsqueeze(3), self.weights.get(f"{self.prefix}{name}.bias"))


def linear(hidden: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    from torch.nn import functional as F

    return F.conv2d(hidden, weight[:, :, None, None], bias)


def channels_first(tokens: Tensor) -> Tensor:
    """[1, tokens, channels] to [1, channels, 1, tokens]."""
    return tokens.transpose(1, 2).unsqueeze(2)


def channels_last(hidden: Tensor) -> Tensor:
    return hidden.squeeze(2).transpose(1, 2)


def join_rows(hidden: Tensor, text_mask: Tensor) -> Tensor:
    """Both as one [1, TOKENS + 1, LLM_WIDTH] tensor, with zeros for the mask's missing channels."""
    import torch

    mask_row = torch.cat([text_mask, torch.zeros(1, LLM_WIDTH - PADDED_TEXT_TOKENS, 1, 1)], dim=1)
    return channels_last(torch.cat([hidden, mask_row], dim=3))


def split_rows(joined: Tensor, hidden: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """The hidden tokens and the text mask that a later part of the LLM reads. The second part finds both in the rows of
    the first, the parts after it get newer hidden tokens."""
    first_hidden, mask_row = channels_first(joined).split([TOKENS, 1], dim=3)
    return first_hidden if hidden is None else channels_first(hidden), mask_row[:, :PADDED_TEXT_TOKENS]


def split_heads(hidden: Tensor, head_dim: int) -> Tensor:
    """[1, heads * head_dim, 1, tokens] to [1, head_dim, heads, tokens]."""
    import torch

    return torch.cat(hidden.split(head_dim, dim=1), dim=2)


def attention(query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None = None) -> Tensor:
    """[1, head_dim, heads, tokens], with the softmax over the channel axis. Each key and value head serves a group of
    query heads."""
    import torch

    group = query.shape[2] // key.shape[2]
    if group > 1:
        key, value = (
            torch.cat([head for head in heads.split(1, dim=2) for _ in range(group)], dim=2) for heads in (key, value)
        )
    # n batch, h head, w query token. Scores: c channel, q key token. Attended: c key token, q value channel.
    scores = torch.einsum("nchw,nchq->nqhw", query, key)
    if mask is not None:
        scores = scores + mask
    return torch.einsum("nchw,nqhc->nqhw", scores.softmax(dim=1), value)


def rotary_embedding(tokens: int) -> tuple[Tensor, Tensor]:
    """The cosines and sines of each token's position, each [1, HEAD_DIM / 2, 1, tokens]."""
    import torch

    frequencies = ROTARY_BASE ** (-torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM)
    angles = (frequencies[:, None] * torch.arange(tokens))[None, :, None]
    return angles.cos().float(), angles.sin().float()


def rotate(heads: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    import torch

    first, second = heads.split(HEAD_DIM // 2, dim=1)
    return torch.cat([first * cosine - second * sine, second * cosine + first * sine], dim=1)


def rms_norm(hidden: Tensor, scale: Tensor) -> Tensor:
    """In the one form the compiler recognizes as RMSNorm."""
    import torch

    root = torch.sqrt((hidden * hidden).mean(1, keepdim=True) + 1e-6)
    return hidden / root * scale.reshape(1, -1, 1, 1)


def layer_norm(hidden: Tensor, epsilon: float, scale: Tensor | None = None, shift: Tensor | None = None) -> Tensor:
    from torch.nn import functional as F

    return F.layer_norm(hidden.permute(0, 2, 3, 1), hidden.shape[1:2], scale, shift, epsilon).permute(0, 3, 1, 2)


def modulate(hidden: Tensor, modulation: tuple[Tensor, ...], index: int) -> Tensor:
    return hidden * modulation[2 * index] + modulation[2 * index + 1]


def tanh_gelu(hidden: Tensor) -> Tensor:
    """The checkpoint's tanh GELU, exactly, written with the sigmoid the MLA runs."""
    scale = 2 * math.sqrt(2 / math.pi)
    return hidden * (hidden * (hidden * hidden * (0.044715 * scale) + scale)).sigmoid()
