"""Rebuild Cohere Transcribe 2.0 Nano in PyTorch from its checkpoint, rewrite the encoder for one fixed clip, and
export it with a one-token decoder step.

The encoder takes one clip of log-mel features padded to the processor's longest clip, 35 s. Two more inputs carry
the padding: `padding_masks` zeroes the padded frames after each subsampling convolution and before each block's
depthwise convolution, and `attention_bias` keeps every block's attention off the padded rows. The encoder ends with
every decoder layer's cross-attention keys and values, so those projections run once per clip on the MLA. The
decoder step runs one token on the CPU, with its self-attention cache, the encoder's keys and values, and the
padding of both as inputs.

The Model Compiler's transformers has no Cohere ASR v2 model, so the modules read the checkpoint's own tensors, and
the check compares the graphs with the upstream outputs convert.py bundles.

Run with --weights weights.pth --output-dir graphs.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version

MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_ID = "model"

SAMPLE_RATE = 16000
# Audio samples per log-mel frame.
HOP_LENGTH = 160
MEL_BINS = 128
# Log-mel frames per row after each of the encoder's three subsampling convolutions.
SUBSAMPLING_STRIDES = (2, 4, 8)
# The three mask segments of padding_masks, and attention_bias, are each padded to a multiple of this many values.
MASK_ALIGNMENT = 16
# Added to the attention scores of padded rows and unwritten cache slots. Their softmax weight is then zero, and the
# value stays finite in BF16, which float("-inf") does not.
MASKED_ATTENTION_BIAS = -10000.0

INPUTS = ("features", "padding_masks", "attention_bias")
OUTPUT = "cross_states"
DECODER_INPUTS = (
    "token",
    "position",
    "past_keys",
    "past_values",
    "self_bias",
    "cross_keys",
    "cross_values",
    "cross_bias",
)
DECODER_OUTPUTS = ("logits", "next_keys", "next_values")
# The graphs prepare_model writes: the compiled component, then the one the CPU runs.
GRAPHS = {COMPONENT_ID: "model.onnx", "decoder": "decoder.onnx"}
BUNDLE_ENTRIES = {"state_dict", "assets", "frontend", "reference"}
TOKENIZER_FILE = "tokenizer.json"
PROCESSOR_FILE = "processor_config.json"
FRONTEND_FILE = "frontend.npz"
RUNTIME_CONFIG_FILE = "runtime_config.json"
RUNTIME_FILES = (TOKENIZER_FILE, PROCESSOR_FILE, FRONTEND_FILE, RUNTIME_CONFIG_FILE)
# The ONNX IR version every exported graph declares.
IR_VERSION = 8

# The largest differences the checks allow, against the upstream outputs in the bundle.
ENCODER_ATOL, ENCODER_RTOL = 3e-3, 2e-4
LOGITS_ATOL, LOGITS_RTOL = 3e-3, 2e-4


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported Cohere Transcribe 2.0 Nano source: {message}")


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


@dataclass(frozen=True)
class Clip:
    """The encoder's fixed clip, and every size that follows from it.

    `mel_frames` is the processor's longest clip in log-mel frames, and `state_size` the width of the keys and
    values of every decoder layer the encoder returns per row.
    """

    mel_frames: int
    state_size: int

    @property
    def stage_frames(self) -> tuple[int, ...]:
        """Rows after each subsampling convolution, which is also the length of that stage's mask segment."""
        return tuple(_ceil_div(self.mel_frames, stride) for stride in SUBSAMPLING_STRIDES)

    @property
    def encoded_frames(self) -> int:
        return self.stage_frames[-1]

    @property
    def mask_offsets(self) -> tuple[int, ...]:
        """Where each stage's mask segment starts in padding_masks."""
        offsets, offset = [], 0
        for frames in self.stage_frames:
            offsets.append(offset)
            offset += _ceil_div(frames, MASK_ALIGNMENT) * MASK_ALIGNMENT
        return tuple(offsets)

    @property
    def input_shapes(self) -> dict[str, list[int]]:
        """The exported encoder's inputs, channel first, in graph order."""
        masks = self.mask_offsets[-1] + _ceil_div(self.encoded_frames, MASK_ALIGNMENT) * MASK_ALIGNMENT
        bias = _ceil_div(self.encoded_frames, MASK_ALIGNMENT) * MASK_ALIGNMENT
        return dict(zip(INPUTS, ([1, 1, self.mel_frames, MEL_BINS], [1, 1, masks, 1], [1, 1, 1, bias]), strict=True))

    @property
    def output_shape(self) -> list[int]:
        return [1, self.encoded_frames, self.state_size]


@dataclass(frozen=True)
class Decoder:
    """The decoder step's sizes: its layers, its grouped self-attention cache of `max_tokens` slots, and its
    vocabulary."""

    layers: int
    heads: int
    key_value_heads: int
    head_size: int
    max_tokens: int
    vocabulary: int

    @property
    def key_cache_shape(self) -> list[int]:
        """Keys are cached transposed, one column per slot, so each score is a plain matrix product."""
        return [self.layers, self.key_value_heads, self.head_size, self.max_tokens]

    @property
    def value_cache_shape(self) -> list[int]:
        return [self.layers, self.key_value_heads, self.max_tokens, self.head_size]

    def shapes(self, clip: Clip) -> dict[str, list[int]]:
        """The decoder step's input and output shapes, in graph order."""
        rows = clip.encoded_frames
        values = (
            [1, 1],
            [1],
            self.key_cache_shape,
            self.value_cache_shape,
            [1, 1, self.max_tokens],
            [self.layers, self.heads, self.head_size, rows],
            [self.layers, self.heads, rows, self.head_size],
            [1, 1, rows],
            [1, self.vocabulary],
            [self.layers, self.key_value_heads, self.head_size, 1],
            [self.layers, self.key_value_heads, 1, self.head_size],
        )
        return dict(zip((*DECODER_INPUTS, *DECODER_OUTPUTS), values, strict=True))


def read_sizes(assets: dict[str, str]) -> tuple[dict[str, Any], Clip, Decoder]:
    """The model configuration, the clip and the decoder step, after checking every assumption the rewrite makes."""
    config = json.loads(assets["config.json"])
    encoder, decoder = config["encoder_config"], config["decoder_config"]
    extractor = json.loads(assets[PROCESSOR_FILE])["feature_extractor"]
    declared = {
        "sampling_rate": (extractor["sampling_rate"], SAMPLE_RATE),
        "hop_length": (extractor["hop_length"], HOP_LENGTH),
        "num_mel_bins": (encoder["num_mel_bins"], MEL_BINS),
        "subsampling_factor": (encoder["subsampling_factor"], SUBSAMPLING_STRIDES[-1]),
        "subsampling_conv_stride": (encoder["subsampling_conv_stride"], 2),
        "subsampling_conv_kernel_size": (encoder["subsampling_conv_kernel_size"], 3),
        "encoder activations": ({encoder["hidden_act"], encoder["subsampling_act"]}, {"silu"}),
        "decoder hidden_act": (decoder["hidden_act"], "silu"),
        "encoder feed_forward_residual_scale": (encoder["feed_forward_residual_scale"], 0.5),
        "encoder qk_norm": (encoder["qk_norm"], True),
        "rope_type": ({encoder["rope_parameters"]["rope_type"], decoder["rope_parameters"]["rope_type"]}, {"default"}),
        "attention_bias": ((encoder["attention_bias"], decoder["attention_bias"]), (False, False)),
        "biases of the other encoder layers": (
            (encoder["mlp_bias"], encoder["attention_output_bias"], encoder["convolution_bias"]),
            (True, True, True),
        ),
        "decoder mlp_bias": (decoder["mlp_bias"], False),
        "tie_word_embeddings": (config["tie_word_embeddings"], True),
        "decoder encoder_hidden_size": (decoder["encoder_hidden_size"], encoder["hidden_size"]),
    }
    for name, (found, expected) in declared.items():
        _require(found == expected, f"expected {name} {expected}, found {found}")
    clip_frames = int(extractor["max_audio_clip_s"] * SAMPLE_RATE) // HOP_LENGTH
    clip = Clip(mel_frames=clip_frames, state_size=2 * decoder["num_hidden_layers"] * decoder["hidden_size"])
    steps = Decoder(
        layers=decoder["num_hidden_layers"],
        heads=decoder["num_attention_heads"],
        key_value_heads=decoder["num_key_value_heads"],
        head_size=decoder["head_dim"],
        max_tokens=json.loads(assets["generation_config.json"])["max_length"],
        vocabulary=decoder["vocab_size"],
    )
    _require(
        steps.heads * steps.head_size == decoder["hidden_size"] and steps.heads % steps.key_value_heads == 0,
        f"expected {steps.heads} heads of {steps.head_size} to fill {decoder['hidden_size']} and group evenly over "
        f"{steps.key_value_heads} key and value heads",
    )
    return config, clip, steps


def padding_inputs(clip: Clip, valid_mel_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """padding_masks and attention_bias for a clip whose first `valid_mel_frames` log-mel frames hold audio."""
    shapes = clip.input_shapes
    masks = np.zeros(shapes["padding_masks"], np.float32)
    for stride, offset, frames in zip(SUBSAMPLING_STRIDES, clip.mask_offsets, clip.stage_frames, strict=True):
        masks[:, :, offset : offset + min(_ceil_div(valid_mel_frames, stride), frames)] = 1
    bias = np.zeros(shapes["attention_bias"], np.float32)
    bias[..., _ceil_div(valid_mel_frames, SUBSAMPLING_STRIDES[-1]) :] = MASKED_ATTENTION_BIAS
    return masks, bias


def rotary_tables(positions: int, size: int, theta: float) -> tuple[Any, Any]:
    """The rotary embedding's cosines and sines of each position, (positions, size), as transformers' default RoPE
    computes them."""
    import torch

    frequencies = 1.0 / (theta ** (torch.arange(0, size, 2, dtype=torch.float32) / size))
    angles = torch.arange(positions, dtype=torch.float32)[:, None] * frequencies
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()


def encoder_module(state: dict[str, Any], config: dict[str, Any], clip: Clip) -> Any:
    """The encoder rewritten for one clip: subsampling, Conformer blocks, the final norm, and the keys and values of
    every decoder layer's cross-attention."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    encoder, decoder = config["encoder_config"], config["decoder_config"]
    hidden_size, eps = encoder["hidden_size"], encoder["rms_norm_eps"]
    heads = encoder["num_attention_heads"]
    head_size = hidden_size // heads
    rows = clip.encoded_frames
    offsets, lengths = clip.mask_offsets, clip.stage_frames

    def weight(name: str) -> torch.Tensor:
        return state[name].to(torch.float32)

    def loaded(module: nn.Module, prefix: str) -> nn.Module:
        module.load_state_dict({name: state[prefix + name] for name in module.state_dict()})
        return module.float()

    def rms_norm(hidden: torch.Tensor, scale: torch.Tensor, dim: int, eps: float = eps) -> torch.Tensor:
        return hidden / torch.sqrt((hidden * hidden).mean(dim, keepdim=True) + eps) * scale

    class Subsampling(nn.Module):
        """Upstream's subsampling with the padding masks as an input, and its Flatten and Linear as one Conv."""

        def __init__(self, state: dict[str, Any]) -> None:
            super().__init__()
            prefix = "encoder.pre_encode."
            channels = encoder["subsampling_conv_channels"]
            self.first = loaded(nn.Conv2d(1, channels, 3, stride=2, padding=1), prefix + "conv.0.")
            self.depthwise = nn.ModuleList(
                loaded(nn.Conv2d(channels, channels, 3, stride=2, padding=1, groups=channels), f"{prefix}conv.{i}.")
                for i in (2, 5)
            )
            self.pointwise = nn.ModuleList(
                loaded(nn.Conv2d(channels, channels, 1), f"{prefix}conv.{i}.") for i in (3, 6)
            )
            linear = state[prefix + "out.weight"].to(torch.float32)
            # Upstream flattens channels then frequency before its Linear. A Conv whose kernel spans the frequency
            # axis reads the same values in the same order.
            self.register_buffer("weight", linear.reshape(linear.shape[0], channels, 1, -1))
            self.register_buffer("bias", state[prefix + "out.bias"].to(torch.float32))

        def forward(self, features: torch.Tensor, padding_masks: torch.Tensor) -> torch.Tensor:
            def masked(hidden: torch.Tensor, stage: int) -> torch.Tensor:
                return hidden * padding_masks[:, :, offsets[stage] : offsets[stage] + lengths[stage]]

            hidden = F.silu(masked(self.first(features), 0))
            for stage, (depthwise, pointwise) in enumerate(zip(self.depthwise, self.pointwise, strict=True), start=1):
                # Upstream also masks after the depthwise convolution. A pointwise output depends on its own row
                # only, so the mask after it alone gives the same rows.
                hidden = F.silu(masked(pointwise(depthwise(hidden)), stage))
            hidden = F.conv2d(hidden, self.weight, self.bias)
            return hidden.permute(0, 2, 3, 1).reshape(1, rows, -1)

    cosines, sines = rotary_tables(rows, head_size, encoder["rope_parameters"]["rope_theta"])

    class Block(nn.Module):
        """One Conformer block with its attention on 4D channel-first tensors, one fused query, key and value
        projection, and each feed-forward's 0.5 residual factor folded into its last weights."""

        def __init__(self, state: dict[str, Any], index: int) -> None:
            super().__init__()
            prefix = f"encoder.layers.{index}."
            for name in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"):
                self.register_buffer(name, weight(f"{prefix}{name}.weight"))
            self.gates = nn.ModuleList(
                loaded(nn.Linear(hidden_size, encoder["intermediate_size"]), f"{prefix}{name}.gate_proj.")
                for name in ("feed_forward1", "feed_forward2")
            )
            self.ups = nn.ModuleList(
                loaded(nn.Linear(hidden_size, encoder["intermediate_size"]), f"{prefix}{name}.up_proj.")
                for name in ("feed_forward1", "feed_forward2")
            )
            self.downs = nn.ModuleList(
                loaded(nn.Linear(encoder["intermediate_size"], hidden_size), f"{prefix}{name}.down_proj.")
                for name in ("feed_forward1", "feed_forward2")
            )
            for down in self.downs:
                down.weight.data *= encoder["feed_forward_residual_scale"]
                down.bias.data *= encoder["feed_forward_residual_scale"]

            attention = prefix + "self_attn."
            projections = [weight(f"{attention}linear_{name}.weight") for name in ("q", "k", "v")]
            self.register_buffer("qkv_weight", torch.cat(projections)[:, :, None, None])
            self.register_buffer("output_weight", weight(attention + "linear_out.weight")[:, :, None, None])
            self.register_buffer("output_bias", weight(attention + "linear_out.bias"))
            self.register_buffer("query_norm", weight(attention + "q_norm.weight").reshape(1, head_size, 1, 1))
            self.register_buffer("key_norm", weight(attention + "k_norm.weight").reshape(1, head_size, 1, 1))
            self.register_buffer("cosines", cosines.T.reshape(1, head_size, 1, rows))
            self.register_buffer("sines", sines.T.reshape(1, head_size, 1, rows))

            convolution = prefix + "conv."
            self.pointwise1 = loaded(nn.Conv1d(hidden_size, 2 * hidden_size, 1), convolution + "pointwise_conv1.")
            kernel = encoder["conv_kernel_size"]
            self.depthwise = loaded(
                nn.Conv1d(hidden_size, hidden_size, kernel, padding=(kernel - 1) // 2, groups=hidden_size),
                convolution + "depthwise_conv.",
            )
            self.batch_norm = loaded(nn.BatchNorm1d(hidden_size), convolution + "batch_norm.")
            self.pointwise2 = loaded(nn.Conv1d(hidden_size, hidden_size, 1), convolution + "pointwise_conv2.")

        def feed_forward(self, index: int, hidden: torch.Tensor) -> torch.Tensor:
            return self.downs[index](F.silu(self.gates[index](hidden)) * self.ups[index](hidden))

        def split_heads(self, values: torch.Tensor) -> torch.Tensor:
            """(1, heads * head size, 1, rows) to (1, head size, heads, rows): channel h * size + d is head h."""
            return torch.cat(values.split(head_size, dim=1), dim=2)

        def rotate(self, values: torch.Tensor) -> torch.Tensor:
            """The rotary embedding on the head-size axis: each half turned by the other's angle."""
            half = head_size // 2
            turned = torch.cat((-values[:, half:], values[:, :half]), dim=1)
            return values * self.cosines + turned * self.sines

        def attention(self, hidden: torch.Tensor, attention_bias: torch.Tensor) -> torch.Tensor:
            qkv = F.conv2d(hidden.transpose(1, 2).unsqueeze(2), self.qkv_weight)
            query, key, value = [self.split_heads(item) for item in qkv.split(hidden_size, dim=1)]
            query = self.rotate(rms_norm(query, self.query_norm, 1))
            key = self.rotate(rms_norm(key, self.key_norm, 1))
            # Scores are (1, key row, head, query row), so the softmax over keys runs on the channel axis.
            scores = torch.einsum("nchw,nchq->nqhw", query, key) * head_size**-0.5
            key_bias = attention_bias[..., :rows].reshape(1, rows, 1, 1)
            weights = F.softmax(scores + key_bias, dim=1)
            attended = torch.einsum("nchw,nqhc->nqhw", weights, value)
            attended = torch.cat(attended.split(1, dim=2), dim=1)
            return F.conv2d(attended, self.output_weight, self.output_bias).squeeze(2).transpose(1, 2)

        def convolution(self, hidden: torch.Tensor, padding_masks: torch.Tensor) -> torch.Tensor:
            gated = F.glu(self.pointwise1(hidden.transpose(1, 2)), dim=1)
            # The bias masks keys only, so a padded row still holds values. The mask keeps them out of the
            # depthwise convolution's neighbours.
            gated = gated * padding_masks[:, :, offsets[-1] : offsets[-1] + rows, 0]
            gated = F.silu(self.batch_norm(self.depthwise(gated)))
            return self.pointwise2(gated).transpose(1, 2)

        def forward(
            self, hidden: torch.Tensor, padding_masks: torch.Tensor, attention_bias: torch.Tensor
        ) -> torch.Tensor:
            hidden = hidden + self.feed_forward(0, rms_norm(hidden, self.norm_feed_forward1, -1))
            hidden = hidden + self.attention(rms_norm(hidden, self.norm_self_att, -1), attention_bias)
            hidden = hidden + self.convolution(rms_norm(hidden, self.norm_conv, -1), padding_masks)
            return hidden + self.feed_forward(1, rms_norm(hidden, self.norm_feed_forward2, -1))

    class Encoder(nn.Module):
        """The blocks and the final norm, then each decoder layer's cross-attention keys, normalized per head, and
        values, with upstream's projection to the decoder's width folded into each."""

        def __init__(self, state: dict[str, Any]) -> None:
            super().__init__()
            self.subsampling = Subsampling(state)
            self.blocks = nn.ModuleList(Block(state, index) for index in range(encoder["num_hidden_layers"]))
            self.register_buffer("final_norm", weight("encoder.final_norm.weight"))
            bridge = weight("transf_decoder._decoder.encoder_bridge.weight").double()
            projections = []
            for index in range(decoder["num_hidden_layers"]):
                prefix = f"transf_decoder._decoder.layers.{index}.cross_attention."
                for name in ("k", "v"):
                    projections.append((weight(f"{prefix}{name}_proj.weight").double() @ bridge).float())
                key_norm = weight(prefix + "k_norm.weight")
                self.register_buffer(f"key_norm{index}", key_norm.reshape(1, decoder["head_dim"], 1, 1))
            self.register_buffer("projections", torch.stack(projections))

        def normalized_keys(self, hidden: torch.Tensor, index: int) -> torch.Tensor:
            """One decoder layer's keys, each head normalized on the channel axis of a (1, head size, head, row)
            tensor, the form the blocks' query and key norms take. The compiler runs that norm on the MLA, but not
            the same norm on the last axis of the keys split into heads."""
            size = decoder["head_dim"]
            keys = F.conv2d(hidden.transpose(1, 2).unsqueeze(2), self.projections[2 * index][:, :, None, None])
            heads = torch.cat(keys.split(size, dim=1), dim=2)
            heads = rms_norm(heads, getattr(self, f"key_norm{index}"), 1, decoder["rms_norm_eps"])
            return torch.cat(heads.split(1, dim=2), dim=1).squeeze(2).transpose(1, 2)

        def forward(
            self, features: torch.Tensor, padding_masks: torch.Tensor, attention_bias: torch.Tensor
        ) -> torch.Tensor:
            hidden = self.subsampling(features, padding_masks)
            for block in self.blocks:
                hidden = block(hidden, padding_masks, attention_bias)
            hidden = rms_norm(hidden, self.final_norm, -1)
            states = []
            for index in range(decoder["num_hidden_layers"]):
                states += [self.normalized_keys(hidden, index), F.linear(hidden, self.projections[2 * index + 1])]
            return torch.cat(states, dim=-1)

    return Encoder(state).eval()


def decoder_module(state: dict[str, Any], config: dict[str, Any], steps: Decoder) -> Any:
    """One decoder step: the token at `position` through every layer, with the self-attention cache of the earlier
    tokens and the encoder's cross-attention keys and values as inputs. It returns the next token's logits and the
    token's own keys and values, which the caller writes into the cache at `position`."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    decoder = config["decoder_config"]
    eps = decoder["rms_norm_eps"]
    width = decoder["hidden_size"]
    groups = steps.heads // steps.key_value_heads
    scaling = steps.head_size**-0.5

    def weight(name: str) -> torch.Tensor:
        return state[name].to(torch.float32)

    def rms_norm(hidden: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return hidden / torch.sqrt((hidden * hidden).mean(-1, keepdim=True) + eps) * scale

    def rotate(values: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
        half = steps.head_size // 2
        return values * cosine + torch.cat((-values[..., half:], values[..., :half]), dim=-1) * sine

    class Step(nn.Module):
        def __init__(self, state: dict[str, Any]) -> None:
            super().__init__()
            self.register_buffer("embedding", weight("transf_decoder._decoder.embedding.token_embedding.weight"))
            self.register_buffer("final_norm", weight("transf_decoder._decoder.final_norm.weight"))
            cosines, sines = rotary_tables(steps.max_tokens, steps.head_size, decoder["rope_parameters"]["rope_theta"])
            self.register_buffer("cosines", cosines)
            self.register_buffer("sines", sines)
            self.layers = []
            for index in range(steps.layers):
                prefix = f"transf_decoder._decoder.layers.{index}."
                names = [
                    f"{prefix}{name}.weight"
                    for name in (
                        "self_norm",
                        *(f"self_attention.{part}" for part in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm")),
                        "self_attention.k_norm",
                        "cross_norm",
                        *(f"cross_attention.{part}" for part in ("q_proj", "o_proj", "q_norm")),
                        "ffn_norm",
                        *(f"ffn.{part}" for part in ("gate_proj", "up_proj", "down_proj")),
                    )
                ]
                layer = {}
                for name in names:
                    key = name[len(prefix) : -len(".weight")].replace(".", "_")
                    self.register_buffer(f"layer{index}_{key}", weight(name))
                    layer[key] = f"layer{index}_{key}"
                self.layers.append(layer)

        def forward(
            self,
            token: torch.Tensor,
            position: torch.Tensor,
            past_keys: torch.Tensor,
            past_values: torch.Tensor,
            self_bias: torch.Tensor,
            cross_keys: torch.Tensor,
            cross_values: torch.Tensor,
            cross_bias: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            hidden = self.embedding[token[0]]
            cosine, sine = self.cosines[position], self.sines[position]
            next_keys, next_values = [], []
            for index, names in enumerate(self.layers):
                layer = {key: getattr(self, name) for key, name in names.items()}
                normed = rms_norm(hidden, layer["self_norm"])
                query = F.linear(normed, layer["self_attention_q_proj"]).reshape(1, -1, steps.head_size)
                # The attention scaling sits in the query norm's weight. ONNX Runtime fuses a separate scaling into
                # the score MatMul, and that fused kernel runs this matrix-vector product four times slower.
                query = rms_norm(query, layer["self_attention_q_norm"] * scaling)
                key = F.linear(normed, layer["self_attention_k_proj"]).reshape(1, -1, steps.head_size)
                key = rms_norm(key, layer["self_attention_k_norm"])
                value = F.linear(normed, layer["self_attention_v_proj"]).reshape(-1, 1, steps.head_size)
                # Head h reads key and value head h // groups, as upstream's repeat_kv lays them out.
                query = rotate(query, cosine, sine).reshape(steps.key_value_heads, groups, steps.head_size)
                key = rotate(key, cosine, sine).reshape(-1, 1, steps.head_size)
                next_keys.append(key.transpose(1, 2))
                next_values.append(value)
                # The token's own key and value stay out of the cache: its score sits after the cached ones, and
                # it always attends to itself. Nothing copies the cache.
                cached = torch.matmul(query, past_keys[index]) + self_bias
                scores = torch.cat((cached, (query * key).sum(-1, keepdim=True)), dim=-1)
                weights = F.softmax(scores, dim=-1)
                attended = torch.matmul(weights[..., :-1], past_values[index]) + weights[..., -1:] * value
                hidden = hidden + F.linear(attended.reshape(1, width), layer["self_attention_o_proj"])

                normed = rms_norm(hidden, layer["cross_norm"])
                query = F.linear(normed, layer["cross_attention_q_proj"]).reshape(steps.heads, 1, steps.head_size)
                query = rms_norm(query, layer["cross_attention_q_norm"] * scaling)
                scores = torch.matmul(query, cross_keys[index]) + cross_bias
                attended = torch.matmul(F.softmax(scores, dim=-1), cross_values[index]).reshape(1, width)
                hidden = hidden + F.linear(attended, layer["cross_attention_o_proj"])

                normed = rms_norm(hidden, layer["ffn_norm"])
                gated = F.silu(F.linear(normed, layer["ffn_gate_proj"])) * F.linear(normed, layer["ffn_up_proj"])
                hidden = hidden + F.linear(gated, layer["ffn_down_proj"])
            logits = F.linear(rms_norm(hidden, self.final_norm), self.embedding)
            return logits, torch.stack(next_keys), torch.stack(next_values)

    return Step(state).eval()


def export_graph(module: Any, arguments: tuple, inputs: tuple[str, ...], outputs: tuple[str, ...], path: Path) -> None:
    """Export one module at the shapes of its example arguments, fold its constants, and save it."""
    import onnx
    import torch
    from onnxsim import simplify

    with torch.inference_mode():
        torch.onnx.export(
            module,
            arguments,
            str(path),
            input_names=list(inputs),
            output_names=list(outputs),
            opset_version=onnx_opset_version(),
            dynamo=False,
            do_constant_folding=True,
        )
    graph = onnx.load(path)
    graph.ir_version = IR_VERSION
    graph, valid = simplify(graph)
    if not valid:
        raise RuntimeError(f"onnxsim could not validate the simplified export of {path.name}")
    onnx.save_model(graph, path)


def export_graphs(state: dict[str, Any], config: dict[str, Any], clip: Clip, steps: Decoder, paths: dict) -> None:
    """Export the rewritten encoder and the decoder step."""
    import torch

    shapes = clip.input_shapes
    masks, bias = (torch.from_numpy(value) for value in padding_inputs(clip, clip.mel_frames))
    encoder = encoder_module(state, config, clip)
    export_graph(encoder, (torch.zeros(shapes["features"]), masks, bias), INPUTS, (OUTPUT,), paths[COMPONENT_ID])
    del encoder

    shapes = steps.shapes(clip)
    arguments = (
        torch.zeros(shapes["token"], dtype=torch.int64),
        torch.zeros(shapes["position"], dtype=torch.int64),
        *(torch.zeros(shapes[name]) for name in DECODER_INPUTS[2:]),
    )
    export_graph(decoder_module(state, config, steps), arguments, DECODER_INPUTS, DECODER_OUTPUTS, paths["decoder"])


def validate_graph(path: Path, inputs: dict[str, list[int]], outputs: dict[str, list[int]]) -> None:
    """Check one written graph: its opset, its input and output names in order with their static shapes, and
    ONNX's own checks."""
    import onnx

    model = onnx.load(path, load_external_data=False)
    require_onnx_opset_version(model)
    for kind, values, expected in (("inputs", model.graph.input, inputs), ("outputs", model.graph.output, outputs)):
        found = {value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim] for value in values}
        _require(
            list(found.items()) == list(expected.items()), f"{path.name} has the {kind} {found}, expected {expected}"
        )
    # The checker reads a model above 2 GiB only from its path.
    onnx.checker.check_model(str(path))


def runtime_config(clip: Clip, steps: Decoder, config: dict[str, Any]) -> dict[str, Any]:
    """What an application needs beside the files to run the package: the clip, its sizes and the decoder's."""
    return {
        "sample_rate": SAMPLE_RATE,
        "hop_length": HOP_LENGTH,
        "mel_frames": clip.mel_frames,
        "encoded_frames": clip.encoded_frames,
        "subsampling_factor": SUBSAMPLING_STRIDES[-1],
        "padding_mask_segments": [
            {"stride": stride, "offset": offset, "frames": frames}
            for stride, offset, frames in zip(SUBSAMPLING_STRIDES, clip.mask_offsets, clip.stage_frames, strict=True)
        ],
        "masked_attention_bias": MASKED_ATTENTION_BIAS,
        # Each encoder tensor as the Model API takes or returns it: FP32, and a 4D tensor channels last.
        "inputs": [
            {"name": name, "shape": [shape[0], *shape[2:], shape[1]]} for name, shape in clip.input_shapes.items()
        ],
        "outputs": [{"name": OUTPUT, "shape": clip.output_shape}],
        "key_cache_shape": steps.key_cache_shape,
        "value_cache_shape": steps.value_cache_shape,
        "cross_keys_shape": steps.shapes(clip)["cross_keys"],
        "cross_values_shape": steps.shapes(clip)["cross_values"],
        "decoder_start_token_id": config["decoder_start_token_id"],
        "eos_token_id": config["eos_token_id"],
    }


def write_runtime_files(bundle: dict[str, Any], clip: Clip, steps: Decoder, config: dict, directory: Path) -> None:
    """Write the files the CPU steps read: the tokenizer, the processor configuration, the log-mel frontend
    arrays, and the runtime configuration."""
    for name in (TOKENIZER_FILE, PROCESSOR_FILE):
        (directory / name).write_bytes(bundle["assets"][name].encode("utf-8"))
    np.savez(directory / FRONTEND_FILE, **{name: array.numpy() for name, array in bundle["frontend"].items()})
    (directory / RUNTIME_CONFIG_FILE).write_text(json.dumps(runtime_config(clip, steps, config), indent=2) + "\n")


def cross_attention_inputs(states: np.ndarray, steps: Decoder) -> tuple[np.ndarray, np.ndarray]:
    """Split the encoder's (1, rows, size) output into the decoder's per-layer cross-attention keys, transposed to
    (layer, head, head size, row), and values, (layer, head, row, head size)."""
    per_layer = states[0].reshape(states.shape[1], steps.layers, 2, steps.heads, steps.head_size)
    keys = np.ascontiguousarray(per_layer[:, :, 0].transpose(1, 2, 3, 0))
    return keys, np.ascontiguousarray(per_layer[:, :, 1].transpose(1, 2, 0, 3))


def _session(path: Path) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    # The check measures each graph as written, without ONNX Runtime's own rewrites.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def compare_with_reference(
    paths: dict[str, Path], reference: dict[str, Any], clip: Clip, steps: Decoder
) -> tuple[float, float]:
    """Compare the exported graphs with the upstream outputs convert.py bundles; the largest differences."""
    encoder = _session(paths[COMPONENT_ID])
    largest_state = 0.0
    states = []
    for features, valid in zip(reference["features"].numpy(), reference["valid_frames"].tolist(), strict=True):
        masks, bias = padding_inputs(clip, valid)
        (actual,) = encoder.run([OUTPUT], dict(zip(INPUTS, (features[None, None], masks, bias), strict=True)))
        states.append(actual)
    del encoder
    for actual, expected, valid in zip(
        states, reference["cross_states"].numpy(), reference["valid_frames"].tolist(), strict=True
    ):
        # Upstream's padded rows hold values the decoder never reads, because the cross-attention bias masks them.
        rows = _ceil_div(valid, SUBSAMPLING_STRIDES[-1])
        np.testing.assert_allclose(actual[0, :rows], expected[:rows], atol=ENCODER_ATOL, rtol=ENCODER_RTOL)
        largest_state = max(largest_state, float(np.max(np.abs(actual[0, :rows] - expected[:rows]))))

    clip_index = int(reference["decoder_clip"])
    valid_rows = _ceil_div(int(reference["valid_frames"][clip_index]), SUBSAMPLING_STRIDES[-1])
    cross_bias = np.zeros([1, 1, clip.encoded_frames], np.float32)
    cross_bias[..., valid_rows:] = MASKED_ATTENTION_BIAS
    cross_keys, cross_values = cross_attention_inputs(states[clip_index], steps)
    keys, values = np.zeros(steps.key_cache_shape, np.float32), np.zeros(steps.value_cache_shape, np.float32)
    self_bias = np.full([1, 1, steps.max_tokens], MASKED_ATTENTION_BIAS, np.float32)
    decoder = _session(paths["decoder"])
    largest_logit = 0.0
    for position, (token, expected) in enumerate(
        zip(reference["tokens"].tolist(), reference["logits"].numpy(), strict=True)
    ):
        feeds = (
            np.array([[token]]),
            np.array([position]),
            keys,
            values,
            self_bias,
            cross_keys,
            cross_values,
            cross_bias,
        )
        logits, next_keys, next_values = decoder.run(None, dict(zip(DECODER_INPUTS, feeds, strict=True)))
        keys[..., position], values[:, :, position] = next_keys[..., 0], next_values[:, :, 0]
        self_bias[..., position] = 0
        np.testing.assert_allclose(logits[0], expected, atol=LOGITS_ATOL, rtol=LOGITS_RTOL)
        largest_logit = max(largest_logit, float(np.max(np.abs(logits[0] - expected))))
    return largest_state, largest_logit


def prepare_model(source: Path, output_dir: Path) -> dict[str, Path]:
    """Export the rewritten encoder and the decoder step from the conversion bundle, write the runtime files beside
    them, and check the graphs against the bundled upstream outputs."""
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    bundle = torch.load(source, map_location="cpu", weights_only=True)
    _require(set(bundle) == BUNDLE_ENTRIES, f"the bundle holds {sorted(bundle)}, expected {sorted(BUNDLE_ENTRIES)}")
    config, clip, steps = read_sizes(bundle["assets"])
    paths = {name: output_dir / filename for name, filename in GRAPHS.items()}
    export_graphs(bundle.pop("state_dict"), config, clip, steps, paths)
    validate_graph(paths[COMPONENT_ID], clip.input_shapes, {OUTPUT: clip.output_shape})
    shapes = steps.shapes(clip)
    validate_graph(
        paths["decoder"],
        {name: shapes[name] for name in DECODER_INPUTS},
        {name: shapes[name] for name in DECODER_OUTPUTS},
    )
    write_runtime_files(bundle, clip, steps, config, output_dir)
    largest_state, largest_logit = compare_with_reference(paths, bundle["reference"], clip, steps)
    print(
        f"Upstream reference check passed, largest cross-attention state difference {largest_state:.2e} and "
        f"logit difference {largest_logit:.2e}: {paths[COMPONENT_ID]}"
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="weights.pth from convert.py")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare_model(args.weights.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
