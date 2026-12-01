"""The PyTorch modules surgery.py exports from Nemotron 3.5 ASR Streaming: one cached encoder call and the decoder
steps.

Upstream keeps its streaming memory in Python cache objects and changes tensor shapes between the first call and
later calls. Each module here takes that memory as tensors of fixed shape and returns the next memory, so one
static graph serves every call. Each rewrite computes what the upstream module computes; tests/build/test_compile.py
measures each against the module it replaces.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class PaddingCache:
    """Stands in for upstream's convolution padding cache: the earlier rows come in as tensors, and the rows to keep
    for the next call are collected in `next`."""

    def __init__(self, states: dict[str, torch.Tensor]) -> None:
        self.states = states
        self.next: dict[str, torch.Tensor] = {}

    def update(self, x: torch.Tensor, key: str, conv: nn.Module) -> torch.Tensor:
        """Prepend the cached rows to x, as the upstream convolutions ask, and keep the last rows of x."""
        cached = self.states[key]
        # A subsampling convolution caches along time, axis 2 of (batch, channel, time, mel). A block's depthwise
        # convolution caches along time too, the last axis of (batch, channel, time).
        axis = 2 if x.ndim == 4 else -1
        padded = torch.cat([cached, x], dim=axis)
        self.next[key] = padded.narrow(axis, x.shape[axis], cached.shape[axis])
        return padded


class SubsamplingStep(nn.Module):
    """The three subsampling convolutions and their projection, with one input shape for every call.

    A recording's first call carries fewer feature frames than a later one, so its features start with zero frames.
    The first rows of the first two convolution stages then come from that padding alone, and upstream never
    computes them. `subsampling_mask` zeroes those rows, their biases included, and is all ones on later calls.
    """

    def __init__(self, model: Any, sizes: Any) -> None:
        super().__init__()
        config = model.config.encoder_config
        self.subsampling = model.encoder.subsampling
        self.scale = model.encoder.input_scale
        self.sizes = sizes
        self.hidden_size = config.hidden_size
        self.channels = config.subsampling_conv_channels
        self.mel_bins_out = config.subsampling_out_hidden_size // config.subsampling_conv_channels

    def forward(
        self,
        features: torch.Tensor,
        sub0: torch.Tensor,
        sub1: torch.Tensor,
        sub2: torch.Tensor,
        subsampling_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        subsampling, sizes = self.subsampling, self.sizes
        cache = PaddingCache(
            {"subsampling.0": sub0[..., : sizes.padded_mel_bins], "subsampling.1": sub1, "subsampling.2": sub2}
        )

        x = subsampling.act_fn(subsampling.conv_in(features.unsqueeze(1), padding_cache=cache))
        x = x * subsampling_mask[:, :, : sizes.stage_1_rows, :]

        x, _ = subsampling.layers[0](x, None, padding_cache=cache)
        stage_2_mask = subsampling_mask[:, :, sizes.stage_2_mask_row : sizes.stage_2_mask_row + sizes.stage_2_rows, :]
        x = subsampling.act_fn(x) * stage_2_mask

        x, _ = subsampling.layers[1](x, None, padding_cache=cache)
        x = subsampling.act_fn(x)

        # The linear layer over each frame's channels and mel bins, as a convolution over the 4D tensor.
        weight = subsampling.linear.weight.reshape(self.hidden_size, self.channels, 1, self.mel_bins_out)
        x = F.conv2d(x, weight, subsampling.linear.bias)
        x = x.permute(0, 2, 3, 1).reshape(1, sizes.chunk_frames, self.hidden_size) * self.scale
        return x, cache.next["subsampling.1"], cache.next["subsampling.2"]


class BlockStep(nn.Module):
    """One conformer block on a chunk, with its attention keys and values and its convolution rows as tensors.

    Attention runs on 4D tensors laid out (batch, head size, head, time), with the query, key and value projections
    fused into one 1x1 convolution. The checkpoint's projections have no bias, which surgery.chunk_sizes checks.
    `attention_bias` hides the key slots a recording has not filled yet.
    """

    def __init__(self, model: Any, index: int, sizes: Any) -> None:
        super().__init__()
        config = model.config.encoder_config
        self.block = model.encoder.layers[index]
        self.cache_key = f"conv.{index}"
        self.frames = sizes.chunk_frames
        self.history = sizes.history_frames
        self.hidden_size = config.hidden_size
        self.heads = config.num_attention_heads
        self.head_size = config.hidden_size // config.num_attention_heads
        attention = self.block.self_attn
        projections = (attention.q_proj, attention.k_proj, attention.v_proj)
        zeros = torch.zeros(1, self.frames, self.hidden_size)
        self.register_buffer("positions", model.encoder.encode_positions(zeros, cached_frames=self.history))
        self.register_buffer("qkv_weight", torch.cat([p.weight.detach() for p in projections])[:, :, None, None])
        self.register_buffer("attention_output_weight", attention.o_proj.weight.detach()[:, :, None, None])

    def heads_apart(self, value: torch.Tensor) -> torch.Tensor:
        """(batch, hidden, 1, time) to (batch, head size, head, time)."""
        return torch.cat(value.split(self.head_size, dim=1), dim=2)

    def per_head(self, bias: torch.Tensor) -> torch.Tensor:
        """A (head, head size) bias to (1, head size, head, 1)."""
        return bias.reshape(1, self.heads, self.head_size, 1).permute(0, 2, 1, 3)

    def forward(
        self,
        hidden: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        conv: torch.Tensor,
        attention_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        block, attention = self.block, self.block.self_attn
        frames, key_count = self.frames, self.history + self.frames
        x = hidden + 0.5 * block.feed_forward1(block.norm_feed_forward1(hidden))

        normalized = block.norm_self_att(x)
        projections = F.conv2d(normalized.transpose(1, 2).unsqueeze(2), self.qkv_weight)
        q, k, v = [self.heads_apart(part) for part in projections.split(self.hidden_size, dim=1)]
        k = torch.cat([keys, k], dim=3)
        v = torch.cat([values, v], dim=3)

        # Upstream scores every relative position and shifts the result. Query i reads only the positions from
        # frames - 1 - i on, one per key, so the first key_count + frames - 1 positions cover every query.
        positions = attention.relative_k_proj(self.positions)[:, : key_count + frames - 1]
        positions = positions.reshape(1, key_count + frames - 1, self.heads, self.head_size).permute(0, 3, 2, 1)
        by_position = torch.einsum("nchw,nchq->nqhw", q + self.per_head(attention.bias_v), positions)
        shifted = [by_position[:, frames - 1 - i : frames - 1 - i + key_count, :, i : i + 1] for i in range(frames)]
        position_scores = torch.cat(shifted, dim=3) * attention.scaling
        content_scores = torch.einsum("nchw,nchq->nqhw", q + self.per_head(attention.bias_u), k) * attention.scaling
        bias = attention_bias[..., :key_count].permute(0, 3, 1, 2)
        weights = F.softmax(content_scores + position_scores + bias, dim=1)
        attended = torch.einsum("nchw,nqhc->nqhw", weights, v)
        attended = torch.cat(attended.split(1, dim=2), dim=1)
        projected = F.conv2d(attended, self.attention_output_weight, attention.o_proj.bias)
        x = x + projected.squeeze(2).transpose(1, 2)

        cache = PaddingCache({self.cache_key: conv})
        convolution = block.conv
        z = F.glu(convolution.pointwise_conv1(block.norm_conv(x).transpose(1, 2)), dim=1)
        z = convolution.depthwise_conv(z, padding_cache=cache).transpose(1, 2)
        z = convolution.activation(convolution.norm(z))
        z = F.linear(z, convolution.pointwise_conv2.weight[:, :, 0], convolution.pointwise_conv2.bias)
        x = x + z

        x = x + 0.5 * block.feed_forward2(block.norm_feed_forward2(x))
        history = self.history
        return block.norm_out(x), k[:, :, :, -history:], v[:, :, :, -history:], cache.next[self.cache_key]


class ProjectionStep(nn.Module):
    """The language prompt projector and the encoder projection, with their two adjacent linear layers folded."""

    def __init__(self, model: Any, sizes: Any) -> None:
        super().__init__()
        self.linear = model.prompt_projector.linear_1
        self.activation = model.prompt_projector.act
        self.frames = sizes.chunk_frames
        self.language_prompts = model.config.num_prompts
        # No activation separates the prompt projector's second layer from the encoder projection, so they are one
        # affine layer. The product is taken in float64 and stored in the weights' own type.
        tail, projection = model.prompt_projector.linear_2, model.encoder_projector
        dtype = projection.weight.dtype
        weight = projection.weight.detach().double()
        self.register_buffer("weight", (weight @ tail.weight.detach().double()).to(dtype))
        self.register_buffer(
            "bias", F.linear(tail.bias.detach().double(), weight, projection.bias.detach().double()).to(dtype)
        )

    def forward(self, hidden: torch.Tensor, language_one_hot: torch.Tensor) -> torch.Tensor:
        prompt = language_one_hot.expand(1, self.frames, self.language_prompts)
        hidden = self.activation(self.linear(torch.cat([hidden, prompt], dim=-1)))
        return F.linear(hidden, self.weight, self.bias)


class PredictorStep(nn.Module):
    """The prediction network on one token, with its LSTM state as inputs and outputs."""

    def __init__(self, model: Any) -> None:
        super().__init__()
        self.decoder = model.decoder

    def forward(
        self, token: torch.Tensor, hidden: torch.Tensor, cell: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedded = self.decoder.embedding(token)
        output, (next_hidden, next_cell) = self.decoder.lstm(embedded, (hidden, cell))
        return self.decoder.decoder_projector(output), next_hidden, next_cell


class JoinerStep(nn.Module):
    """The joint network on one encoder frame and one prediction."""

    def __init__(self, model: Any) -> None:
        super().__init__()
        self.joint = model.joint

    def forward(self, encoder_frame: torch.Tensor, predictor_output: torch.Tensor) -> torch.Tensor:
        return self.joint(predictor_output, encoder_frame)
