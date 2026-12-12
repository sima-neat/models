"""Rewrite Nemotron 3.5 ASR Streaming into one fixed-shape cached encoder call and export it with its CPU decoder
graphs.

prepare_model restores the checkpoint convert.py bundled, loads it through transformers, and exports three graphs:
the encoder for one chunk of audio, which takes and returns its streaming memory as tensors, and the predictor
and the joiner, which the application runs on the CPU. It also writes the files the application needs beside
them: the tokenizer, the processor configuration, the log-mel filters and runtime_config.json, which holds every
size of the encoder call.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version
from onnx import compose, helper, numpy_helper

# The graphs prepare_model writes, and the files it writes beside them for the application.
ENCODER_GRAPH = "model.onnx"
PREDICTOR_GRAPH = "predictor.onnx"
JOINER_GRAPH = "joiner.onnx"
TOKENIZER_FILE = "tokenizer.json"
PROCESSOR_CONFIG_FILE = "processor_config.json"
FRONTEND_FILE = "frontend.npz"
RUNTIME_CONFIG_FILE = "runtime_config.json"
# The checkpoint file name transformers loads from a model directory.
CHECKPOINT_FILE = "model.safetensors"

# Encoder inputs and outputs. Each block's states are named b<layer>/<state> and returned as b<layer>/next_<state>.
FEATURES = "features"
FEATURE_STATE = "sub0"
SUBSAMPLING_STATES = ("sub1", "sub2")
SUBSAMPLING_MASK = "subsampling_mask"
BLOCK_STATES = ("keys", "values", "conv")
ATTENTION_BIAS = "attention_bias"
LANGUAGE = "language_one_hot"
ENCODED = "encoded"
PREDICTOR_INPUTS = ("token", "hidden", "cell")
PREDICTOR_OUTPUTS = ("prediction", "next_hidden", "next_cell")
JOINER_INPUTS = ("encoder_frame", "predictor_output")
JOINER_OUTPUTS = ("logits",)

# Sizes the fixed-shape inputs are padded to. chunk_sizes checks that the chunk profile fits each.
FEATURE_STATE_WIDTH = 136  # sub0 holds one feature frame with its convolution padding: 131 values at 128 mel bins.
SUBSAMPLING_MASK_ROWS = 48  # Stage 1's rows start at row 0 (16 at 320 ms) and stage 2's at STAGE_2_MASK_ROW (8).
STAGE_2_MASK_ROW = 32
ATTENTION_BIAS_WIDTH = 64  # One score per cached key and per key of the chunk: 60 at 320 ms.
# Added to the attention scores of key slots a recording has not filled yet. Softmax gives them weight 0,
# exp(-10000) being 0 in float32, and the value stays finite in BF16.
MASKED_SCORE = -10000.0

# The mask layout and the three-stage memory assume upstream's subsampling: three 3x3 convolutions of stride 2.
SUBSAMPLING_FACTOR = 8
SUBSAMPLING_KERNEL = 3
SUBSAMPLING_STRIDE = 2

# Bound PyTorch's threads on a shared compile runner.
EXPORT_THREADS = 4
PARITY_THREADS = 2
PARITY_SEED = 440
# The second chunk runs on the memory the first one returned, so the check covers non-zero states.
PARITY_CHUNKS = 2
# Largest allowed difference between the exported encoder and upstream's streaming encoder on any `encoded` value.
# Measured from 1.3e-5 to 5.3e-4 on chunk 2 across Model Compiler machines, with ONNX Runtime 1.21.1 against PyTorch
# 2.8.0, on encoded values up to about 0.6; the limit leaves about twice the largest for another machine's arithmetic.
PARITY_TOLERANCE = 1e-3


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported Nemotron checkpoint: {message}")


@dataclass(frozen=True)
class ChunkSizes:
    """Every size of the exported graphs: the chunk profile, upstream's configuration, and what follows from them.

    A frame is one encoder output, 80 ms of audio. A feature frame is one log-mel row, 10 ms.
    """

    lookahead: int
    history_frames: int
    layers: int
    hidden_size: int
    heads: int
    conv_kernel: int
    mel_bins: int
    subsampling_channels: int
    language_prompts: int
    decoder_layers: int
    decoder_hidden_size: int
    vocabulary: int

    @property
    def chunk_frames(self) -> int:
        """Frames one call returns: one frame and the frames of its lookahead."""
        return self.lookahead + 1

    @property
    def mel_frames(self) -> int:
        return SUBSAMPLING_FACTOR * self.chunk_frames

    @property
    def first_mel_frames(self) -> int:
        """Feature frames of a recording's first call, which has no earlier audio to its left."""
        return 1 + SUBSAMPLING_FACTOR * self.lookahead

    @property
    def padded_mel_bins(self) -> int:
        """Mel bins with the padding upstream's subsampling convolutions add before caching a row."""
        return self.mel_bins + SUBSAMPLING_KERNEL - 1 + SUBSAMPLING_STRIDE - 1

    @property
    def stage_1_rows(self) -> int:
        return self.mel_frames // SUBSAMPLING_STRIDE

    @property
    def stage_2_rows(self) -> int:
        return self.stage_1_rows // SUBSAMPLING_STRIDE

    @property
    def stage_2_mask_row(self) -> int:
        return STAGE_2_MASK_ROW

    @property
    def first_chunk_zero_mask_rows(self) -> list[int]:
        """Mask rows that are 0 on a recording's first call: the stage rows that come from padding alone.

        The first call's features start with mel_frames - first_mel_frames zero frames. Each stride-2 stage halves
        the rows that hold only padding, rounding down.
        """
        stage_1_padding = (self.mel_frames - self.first_mel_frames) // SUBSAMPLING_STRIDE
        stage_2_padding = stage_1_padding // SUBSAMPLING_STRIDE
        return [*range(stage_1_padding), *range(STAGE_2_MASK_ROW, STAGE_2_MASK_ROW + stage_2_padding)]

    def block_inputs(self, layer: int) -> dict[str, tuple[int, ...]]:
        attention_state = (1, self.hidden_size // self.heads, self.heads, self.history_frames)
        shapes = (attention_state, attention_state, (1, self.hidden_size, self.conv_kernel - 1))
        return {f"b{layer:02d}/{state}": shape for state, shape in zip(BLOCK_STATES, shapes, strict=True)}

    def encoder_inputs(self) -> dict[str, tuple[int, ...]]:
        """Each encoder input's shape, in graph order."""
        stage_1_bins = self.mel_bins // SUBSAMPLING_STRIDE + 1
        stage_2_bins = stage_1_bins // SUBSAMPLING_STRIDE + 1
        padding = self.padded_mel_bins - self.mel_bins
        inputs = {
            FEATURES: (1, self.mel_frames, self.mel_bins),
            FEATURE_STATE: (1, 1, 1, FEATURE_STATE_WIDTH),
            SUBSAMPLING_STATES[0]: (1, self.subsampling_channels, 1, stage_1_bins + padding),
            SUBSAMPLING_STATES[1]: (1, self.subsampling_channels, 1, stage_2_bins + padding),
            SUBSAMPLING_MASK: (1, 1, SUBSAMPLING_MASK_ROWS, 1),
            **self.block_inputs(0),
            ATTENTION_BIAS: (1, 1, self.chunk_frames, ATTENTION_BIAS_WIDTH),
        }
        for layer in range(1, self.layers):
            inputs.update(self.block_inputs(layer))
        inputs[LANGUAGE] = (1, 1, self.language_prompts)
        return inputs

    def state_feedback(self) -> dict[str, str]:
        """Each state output and the input that takes it on the next call, in output order."""
        feedback = {f"sub/next_{name}": name for name in SUBSAMPLING_STATES}
        for layer in range(self.layers):
            feedback.update({f"b{layer:02d}/next_{state}": f"b{layer:02d}/{state}" for state in BLOCK_STATES})
        return feedback

    def encoder_outputs(self) -> dict[str, tuple[int, ...]]:
        """Each encoder output's shape, in graph order. A state output has the shape of the input it feeds."""
        inputs = self.encoder_inputs()
        states = {output: inputs[name] for output, name in self.state_feedback().items()}
        return {ENCODED: (1, self.chunk_frames, self.decoder_hidden_size), **states}

    def predictor_inputs(self) -> dict[str, tuple[int, ...]]:
        state = (self.decoder_layers, 1, self.decoder_hidden_size)
        return dict(zip(PREDICTOR_INPUTS, ((1, 1), state, state), strict=True))

    def predictor_outputs(self) -> dict[str, tuple[int, ...]]:
        state = (self.decoder_layers, 1, self.decoder_hidden_size)
        return dict(zip(PREDICTOR_OUTPUTS, ((1, 1, self.decoder_hidden_size), state, state), strict=True))

    def joiner_inputs(self) -> dict[str, tuple[int, ...]]:
        return dict.fromkeys(JOINER_INPUTS, (1, 1, self.decoder_hidden_size))

    def joiner_outputs(self) -> dict[str, tuple[int, ...]]:
        return {JOINER_OUTPUTS[0]: (1, 1, self.vocabulary)}


def chunk_sizes(parameters: dict[str, Any], config: Any, processor_config: dict[str, Any]) -> ChunkSizes:
    """The sizes for a component's chunk profile, checked against what the checkpoint and the rewrites support."""
    encoder = config.encoder_config
    extractor = processor_config["feature_extractor"]
    lookahead, chunk_ms = int(parameters["lookahead"]), int(parameters["chunk_ms"])
    supported = processor_config["supported_num_lookahead_tokens"]
    _require(lookahead in supported, f"lookahead {lookahead} is not one of the trained lookaheads {supported}")
    subsampling = (encoder.subsampling_factor, encoder.subsampling_conv_kernel_size, encoder.subsampling_conv_stride)
    expected = (SUBSAMPLING_FACTOR, SUBSAMPLING_KERNEL, SUBSAMPLING_STRIDE)
    _require(subsampling == expected, f"subsampling factor, kernel and stride are {subsampling}, expected {expected}")
    _require(not encoder.attention_bias, "the attention projections have biases, which BlockStep does not fuse")
    _require(extractor["feature_size"] == encoder.num_mel_bins, "the feature extractor and encoder mel bins differ")
    frame_ms = 1000 * SUBSAMPLING_FACTOR * extractor["hop_length"] / extractor["sampling_rate"]
    _require(
        chunk_ms == (lookahead + 1) * frame_ms,
        f"chunk_ms {chunk_ms} is not lookahead {lookahead} plus one frame of {frame_ms:g} ms each",
    )
    sizes = ChunkSizes(
        lookahead=lookahead,
        history_frames=encoder.sliding_window - 1,
        layers=encoder.num_hidden_layers,
        hidden_size=encoder.hidden_size,
        heads=encoder.num_attention_heads,
        conv_kernel=encoder.conv_kernel_size,
        mel_bins=encoder.num_mel_bins,
        subsampling_channels=encoder.subsampling_conv_channels,
        language_prompts=config.num_prompts,
        decoder_layers=config.num_decoder_layers,
        decoder_hidden_size=config.decoder_hidden_size,
        vocabulary=config.vocab_size,
    )
    # Upstream shows a chunk the whole chunks its attention window covers. The cached keys match only when the
    # window holds a whole number of chunks.
    _require(
        sizes.history_frames % sizes.chunk_frames == 0,
        f"the {sizes.history_frames} cached frames are not a whole number of {sizes.chunk_frames}-frame chunks",
    )
    _require(sizes.padded_mel_bins <= FEATURE_STATE_WIDTH, f"{sizes.mel_bins} mel bins do not fit {FEATURE_STATE}")
    _require(
        sizes.stage_1_rows <= STAGE_2_MASK_ROW and STAGE_2_MASK_ROW + sizes.stage_2_rows <= SUBSAMPLING_MASK_ROWS,
        f"{sizes.mel_frames} feature frames do not fit the {SUBSAMPLING_MASK_ROWS}-row {SUBSAMPLING_MASK}",
    )
    _require(
        sizes.history_frames + sizes.chunk_frames <= ATTENTION_BIAS_WIDTH,
        f"{sizes.history_frames} cached and {sizes.chunk_frames} new frames do not fit {ATTENTION_BIAS}",
    )
    return sizes


def restore_checkpoint(source: Path, directory: Path) -> dict[str, np.ndarray]:
    """Write the bundled checkpoint and its processor files as the directory transformers loads; return the
    log-mel frontend arrays."""
    import torch
    from safetensors.torch import save_file

    bundle = torch.load(source, map_location="cpu", weights_only=True)
    directory.mkdir(parents=True, exist_ok=False)
    for name, content in bundle["assets"].items():
        if Path(name).name != name or not name.endswith(".json"):
            raise ValueError(f"unexpected checkpoint asset {name!r}: expected a JSON file name without a folder")
        (directory / name).write_bytes(content.encode("utf-8"))
    save_file(bundle["state_dict"], directory / CHECKPOINT_FILE, metadata={"format": "pt"})
    return {name: value.numpy() for name, value in bundle["frontend"].items()}


def load_upstream_model(directory: Path) -> Any:
    """The checkpoint in a restored directory as transformers' RNN-T model, without reaching the network."""
    import torch
    from transformers import AutoModelForRNNT

    model = AutoModelForRNNT.from_pretrained(
        directory, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    )
    return model.eval()


def encoder_parts(model: Any, sizes: ChunkSizes) -> tuple[Any, Iterator[Any], Any]:
    """The rewritten encoder as the parts compose_encoder exports: the subsampling step, each block, and the
    projection.

    Upstream keeps its streaming memory in Python cache objects and changes tensor shapes between the first call
    and later calls. Each part takes that memory as tensors of fixed shape and returns the next memory, so one
    static graph serves every call. Each computes what the upstream module computes, and
    tests/build/test_compile.py measures each against the module it replaces. Each class takes the checkpoint as an
    argument, because a class that read it from this function would keep it in memory after prepare_model drops it.
    """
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

        def __init__(self, model: Any, sizes: ChunkSizes) -> None:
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
            stage_2_start = sizes.stage_2_mask_row
            stage_2_mask = subsampling_mask[:, :, stage_2_start : stage_2_start + sizes.stage_2_rows, :]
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
        fused into one 1x1 convolution. The checkpoint's projections have no bias, which chunk_sizes checks.
        `attention_bias` hides the key slots a recording has not filled yet.
        """

        def __init__(self, model: Any, index: int, sizes: ChunkSizes) -> None:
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

        def __init__(self, model: Any, sizes: ChunkSizes) -> None:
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

    # Each block is built when the export reaches it, so one block's fused weights are in memory at a time.
    blocks = (BlockStep(model, index, sizes) for index in range(sizes.layers))
    return SubsamplingStep(model, sizes), blocks, ProjectionStep(model, sizes)


def decoder_parts(model: Any) -> tuple[Any, Any]:
    """The predictor and the joiner as export_graphs exports them: one LSTM step and one joint step."""
    import torch
    from torch import nn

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

    return PredictorStep(model), JoinerStep(model)


def export_part(module: Any, arguments: tuple, inputs: list[str], outputs: list[str], path: Path) -> onnx.ModelProto:
    """Export one module to `path` and return it as a simplified ONNX model, with every shape static."""
    import torch
    from onnxsim import simplify

    module.eval()
    with torch.inference_mode():
        torch.onnx.export(
            module,
            arguments,
            str(path),
            input_names=inputs,
            output_names=outputs,
            opset_version=onnx_opset_version(),
            dynamo=False,
            do_constant_folding=True,
        )
    part, valid = simplify(onnx.load(path))
    if not valid:
        raise RuntimeError(f"onnxsim could not validate the simplified export of {type(module).__name__}")
    return part


def empty_model_like(part: onnx.ModelProto, name: str) -> onnx.ModelProto:
    """A model without nodes that declares the opset and IR version of an exported part."""
    graph = helper.make_graph([], name, [], [])
    return helper.make_model(graph, opset_imports=list(part.opset_import), ir_version=part.ir_version)


def append_graph(
    destination: onnx.ModelProto, part: onnx.ModelProto, prefix: str, renames: dict[str, str]
) -> onnx.GraphProto:
    """Add a part's nodes, weights and value infos to `destination` and return the part's renamed graph.

    Every name of the part gets `prefix`. `renames` then maps a prefixed tensor name to the name it has in
    `destination`, which connects the part to a tensor an earlier part produced or to a shared graph input.
    """
    graph = compose.add_prefix(part, prefix).graph
    for node in graph.node:
        for names in (node.input, node.output):
            for index, name in enumerate(names):
                names[index] = renames.get(name, name)
    for values in (graph.input, graph.output, graph.value_info):
        for value in values:
            value.name = renames.get(value.name, value.name)
    destination.graph.node.extend(graph.node)
    destination.graph.initializer.extend(graph.initializer)
    destination.graph.value_info.extend(graph.value_info)
    return graph


def compose_encoder(model: Any, sizes: ChunkSizes, work_dir: Path) -> onnx.ModelProto:
    """Export the subsampling step, each block and the projection on their own and join them into one graph.

    The whole encoder is larger than the 2 GiB one ONNX file holds, so no single export of it can be simplified.
    """
    import torch

    shapes = sizes.encoder_inputs()
    subsampling, blocks, projection = encoder_parts(model, sizes)
    hidden_shape = (1, sizes.chunk_frames, sizes.hidden_size)
    part_path = work_dir / "part.onnx"

    def add(encoder: onnx.ModelProto, part: onnx.ModelProto, prefix: str, renames: dict[str, str]) -> onnx.GraphProto:
        """Join a part, and make each of its inputs no earlier part produces an encoder input."""
        graph = append_graph(encoder, part, prefix, renames)
        produced = {name for node in encoder.graph.node for name in node.output}
        known = {value.name for value in encoder.graph.input}
        encoder.graph.input.extend(value for value in graph.input if value.name not in produced | known)
        encoder.graph.value_info.extend(graph.output)
        return graph

    subsampling_inputs = [FEATURES, FEATURE_STATE, *SUBSAMPLING_STATES, SUBSAMPLING_MASK]
    arguments = tuple(
        torch.ones(shapes[name]) if name == SUBSAMPLING_MASK else torch.zeros(shapes[name])
        for name in subsampling_inputs
    )
    outputs = ["hidden", *(f"next_{name}" for name in SUBSAMPLING_STATES)]
    part = export_part(subsampling, arguments, subsampling_inputs, outputs, part_path)
    encoder = empty_model_like(part, "nemotron_streaming")
    graph = add(encoder, part, "sub/", {f"sub/{name}": name for name in subsampling_inputs})
    hidden = graph.output[0].name
    state_outputs = list(graph.output[1:])

    for layer, block in enumerate(blocks):
        prefix = f"b{layer:02d}/"
        arguments = (
            torch.zeros(hidden_shape),
            *(torch.zeros(shape) for shape in sizes.block_inputs(layer).values()),
            torch.zeros(shapes[ATTENTION_BIAS]),
        )
        inputs = ["hidden", *BLOCK_STATES, ATTENTION_BIAS]
        outputs = ["next_hidden", *(f"next_{state}" for state in BLOCK_STATES)]
        part = export_part(block, arguments, inputs, outputs, part_path)
        graph = add(encoder, part, prefix, {f"{prefix}hidden": hidden, f"{prefix}{ATTENTION_BIAS}": ATTENTION_BIAS})
        hidden = graph.output[0].name
        state_outputs.extend(graph.output[1:])

    arguments = (torch.zeros(hidden_shape), torch.zeros(shapes[LANGUAGE]))
    part = export_part(projection, arguments, ["hidden", LANGUAGE], [ENCODED], part_path)
    renames = {"projection/hidden": hidden, f"projection/{LANGUAGE}": LANGUAGE, f"projection/{ENCODED}": ENCODED}
    graph = add(encoder, part, "projection/", renames)
    encoder.graph.output.extend([*graph.output, *state_outputs])
    return encoder


def share_attention_bias(encoder: onnx.ModelProto) -> int:
    """Keep one copy of the Slice and Transpose each block applies to attention_bias; return the copies removed.

    Every block is exported on its own, so each prepares the shared input again with equal constants.
    """
    constants = {tensor.name: tensor for tensor in encoder.graph.initializer}
    producers = {name: node for node in encoder.graph.node for name in node.output}
    kept: dict[tuple, str] = {}
    aliases: dict[str, str] = {}
    removed: set[str] = set()
    for node in encoder.graph.node:
        sliced = producers.get(node.input[0]) if node.op_type == "Transpose" else None
        if sliced is None or sliced.op_type != "Slice" or sliced.input[0] != ATTENTION_BIAS:
            continue
        arrays = [numpy_helper.to_array(constants[name]) for name in sliced.input[1:]]
        permutation = tuple(next(item.ints for item in node.attribute if item.name == "perm"))
        signature = (permutation, *((array.dtype.str, array.shape, array.tobytes()) for array in arrays))
        if signature in kept:
            aliases[node.output[0]] = kept[signature]
            removed.update((node.output[0], sliced.output[0]))
        else:
            kept[signature] = node.output[0]

    nodes = [node for node in encoder.graph.node if node.output[0] not in removed]
    for node in nodes:
        for index, name in enumerate(node.input):
            node.input[index] = aliases.get(name, name)
    encoder.graph.ClearField("node")
    encoder.graph.node.extend(nodes)
    return len(aliases)


def graph_interface(path: Path) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
    """A written graph's input and output shapes by name, in graph order."""
    graph = onnx.load(path, load_external_data=False).graph

    def shapes(values: Any) -> dict[str, tuple[int, ...]]:
        return {value.name: tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim) for value in values}

    return shapes(graph.input), shapes(graph.output)


def validate_graph(path: Path, inputs: dict[str, tuple[int, ...]], outputs: dict[str, tuple[int, ...]]) -> None:
    """Require a written graph to pass the ONNX checker at the shared opset with exactly this interface."""
    onnx.checker.check_model(str(path))
    require_onnx_opset_version(onnx.load(path, load_external_data=False))
    found_inputs, found_outputs = graph_interface(path)
    for kind, found, expected in (("inputs", found_inputs, inputs), ("outputs", found_outputs, outputs)):
        if list(found.items()) != list(expected.items()):
            raise ValueError(f"{path.name} {kind} are {found}, expected {expected}")


def export_graphs(model: Any, sizes: ChunkSizes, output_dir: Path, work_dir: Path) -> dict[str, Path]:
    """Write the encoder, predictor and joiner graphs into output_dir and return their paths by name."""
    import torch

    paths = {
        "model": output_dir / ENCODER_GRAPH,
        "predictor": output_dir / PREDICTOR_GRAPH,
        "joiner": output_dir / JOINER_GRAPH,
    }
    with torch.inference_mode():
        encoder = compose_encoder(model, sizes, work_dir)
    shared = share_attention_bias(encoder)
    if shared != sizes.layers - 1:
        raise ValueError(f"shared the {ATTENTION_BIAS} preparation of {shared} blocks, expected {sizes.layers - 1}")
    location = f"{ENCODER_GRAPH}.ext"
    onnx.save_model(encoder, paths["model"], save_as_external_data=True, location=location)
    validate_graph(paths["model"], sizes.encoder_inputs(), sizes.encoder_outputs())

    predictor_shapes, joiner_shapes = sizes.predictor_inputs(), sizes.joiner_inputs()
    # The predictor is traced on the blank token, the token every recording starts from.
    blank_token = torch.full(predictor_shapes["token"], model.config.blank_token_id, dtype=torch.long)
    predictor_arguments = (blank_token, *(torch.zeros(predictor_shapes[name]) for name in PREDICTOR_INPUTS[1:]))
    joiner_arguments = tuple(torch.zeros(shape) for shape in joiner_shapes.values())
    predictor, joiner = decoder_parts(model)
    for name, module, arguments, inputs, outputs in (
        ("predictor", predictor, predictor_arguments, predictor_shapes, sizes.predictor_outputs()),
        ("joiner", joiner, joiner_arguments, joiner_shapes, sizes.joiner_outputs()),
    ):
        onnx.save_model(export_part(module, arguments, list(inputs), list(outputs), paths[name]), paths[name])
        validate_graph(paths[name], inputs, outputs)
    return paths


def runtime_config(sizes: ChunkSizes, config: Any, processor_config: dict[str, Any]) -> dict[str, Any]:
    """What an application needs to call the encoder and decode its output, beyond the tensors' own shapes."""
    extractor = processor_config["feature_extractor"]
    return {
        "sample_rate": extractor["sampling_rate"],
        "frontend": {key: extractor[key] for key in ("n_fft", "hop_length", "win_length", "preemphasis")},
        "chunk_ms": 1000 * sizes.mel_frames * extractor["hop_length"] // extractor["sampling_rate"],
        "lookahead": sizes.lookahead,
        "chunk_frames": sizes.chunk_frames,
        "history_frames": sizes.history_frames,
        "mel_bins": sizes.mel_bins,
        "mel_frames": sizes.mel_frames,
        "first_mel_frames": sizes.first_mel_frames,
        "features_input": FEATURES,
        "feature_state": {
            "input": FEATURE_STATE,
            "width": FEATURE_STATE_WIDTH,
            "left_padding": SUBSAMPLING_KERNEL - 1,
        },
        "subsampling_mask": {
            "input": SUBSAMPLING_MASK,
            "rows": SUBSAMPLING_MASK_ROWS,
            "first_chunk_zero_rows": sizes.first_chunk_zero_mask_rows,
        },
        "attention_bias": {"input": ATTENTION_BIAS, "width": ATTENTION_BIAS_WIDTH, "masked_score": MASKED_SCORE},
        "language": {"input": LANGUAGE, "prompts": sizes.language_prompts},
        "encoded_output": ENCODED,
        "state_feedback": sizes.state_feedback(),
        "decoder_layers": sizes.decoder_layers,
        "decoder_hidden_size": sizes.decoder_hidden_size,
        "blank_token_id": config.blank_token_id,
        "max_symbols_per_step": config.max_symbols_per_step,
    }


def parity_features(sizes: ChunkSizes, chunks: int = PARITY_CHUNKS) -> list[np.ndarray]:
    """Seeded random log-mel features for consecutive calls: the shorter first chunk, then full chunks."""
    rng = np.random.default_rng(PARITY_SEED)
    frames = [sizes.first_mel_frames, *[sizes.mel_frames] * (chunks - 1)]
    return [rng.normal(size=(1, count, sizes.mel_bins)).astype(np.float32) for count in frames]


def upstream_chunks(model: Any, sizes: ChunkSizes, features: list[np.ndarray]) -> list[np.ndarray]:
    """Upstream's streaming encoder and projectors on consecutive chunks, carrying its own caches between them."""
    import torch

    prompt = torch.tensor([model.config.default_prompt_id])
    caches: dict[str, Any] = {"past_key_values": None, "padding_cache": None}
    encoded = []
    with torch.inference_mode():
        for chunk in features:
            output = model.get_audio_features(
                torch.from_numpy(chunk),
                prompt_ids=prompt,
                use_cache=True,
                num_lookahead_tokens=sizes.lookahead,
                output_attention_mask=False,
                **caches,
            )
            caches = {"past_key_values": output.past_key_values, "padding_cache": output.padding_cache}
            encoded.append(output.pooler_output.numpy())
    return encoded


def chunk_inputs(sizes: ChunkSizes, index: int, chunk: np.ndarray) -> dict[str, np.ndarray]:
    """The inputs an application builds for a recording's call `index` from that chunk's log-mel features."""
    inputs = sizes.encoder_inputs()
    features = np.zeros(inputs[FEATURES], np.float32)
    features[:, sizes.mel_frames - chunk.shape[1] :] = chunk
    mask = np.ones(inputs[SUBSAMPLING_MASK], np.float32)
    if index == 0:
        mask[:, :, sizes.first_chunk_zero_mask_rows] = 0
    # The key slots earlier chunks have not filled yet come first.
    empty_slots = sizes.history_frames - min(index * sizes.chunk_frames, sizes.history_frames)
    bias = np.zeros(inputs[ATTENTION_BIAS], np.float32)
    bias[..., :empty_slots] = MASKED_SCORE
    return {FEATURES: features, SUBSAMPLING_MASK: mask, ATTENTION_BIAS: bias}


def feature_state(sizes: ChunkSizes, chunk: np.ndarray) -> np.ndarray:
    """The first subsampling convolution's state for the next call: the chunk's last feature frame, padded."""
    state = np.zeros(sizes.encoder_inputs()[FEATURE_STATE], np.float32)
    left_padding = SUBSAMPLING_KERNEL - 1
    state[..., left_padding : left_padding + sizes.mel_bins] = chunk[:, -1]
    return state


def encoder_chunks(path: Path, sizes: ChunkSizes, features: list[np.ndarray], prompt: int) -> list[np.ndarray]:
    """The exported encoder on consecutive chunks, feeding each state output back as the next call's input."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = PARITY_THREADS
    # The check measures the graph the compiler receives, without ONNX Runtime's own rewrites.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    inputs = {name: np.zeros(shape, np.float32) for name, shape in sizes.encoder_inputs().items()}
    inputs[LANGUAGE][..., prompt] = 1
    feedback = sizes.state_feedback()
    encoded = []
    for index, chunk in enumerate(features):
        inputs.update(chunk_inputs(sizes, index, chunk))

        outputs = dict(zip(sizes.encoder_outputs(), session.run(None, inputs), strict=True))

        encoded.append(outputs[ENCODED])
        inputs.update({name: outputs[output] for output, name in feedback.items()})
        inputs[FEATURE_STATE] = feature_state(sizes, chunk)
    return encoded


def compare_with_upstream(expected: list[np.ndarray], actual: list[np.ndarray]) -> list[float]:
    """Require each chunk's `encoded` to match upstream within PARITY_TOLERANCE; return each chunk's largest error."""
    errors = []
    for index, (want, got) in enumerate(zip(expected, actual, strict=True), start=1):
        np.testing.assert_allclose(got, want, rtol=0, atol=PARITY_TOLERANCE, err_msg=f"{ENCODED} of chunk {index}")
        errors.append(float(np.max(np.abs(got - want))))
    return errors


def prepare_model(source: Path, output_dir: Path, parameters: dict[str, Any]) -> dict[str, Path]:
    """Export the checkpoint for a component's chunk profile, write the application's files, and check the
    encoder against upstream. Returns the path of each graph: model, predictor and joiner."""
    import torch

    torch.set_num_threads(EXPORT_THREADS)
    output_dir.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=output_dir, prefix="checkpoint-") as work:
        checkpoint_dir = Path(work) / "checkpoint"
        frontend = restore_checkpoint(source, checkpoint_dir)
        model = load_upstream_model(checkpoint_dir)
        processor_config = json.loads((checkpoint_dir / PROCESSOR_CONFIG_FILE).read_text(encoding="utf-8"))
        sizes = chunk_sizes(parameters, model.config, processor_config)

        paths = export_graphs(model, sizes, output_dir, Path(work))
        for name in (TOKENIZER_FILE, PROCESSOR_CONFIG_FILE):
            (output_dir / name).write_bytes((checkpoint_dir / name).read_bytes())
        np.savez(output_dir / FRONTEND_FILE, **frontend)
        config = runtime_config(sizes, model.config, processor_config)
        (output_dir / RUNTIME_CONFIG_FILE).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

        torch.set_num_threads(PARITY_THREADS)
        features = parity_features(sizes)
        expected = upstream_chunks(model, sizes, features)
        prompt = model.config.default_prompt_id
        # ONNX Runtime loads the weights again, so the PyTorch copy goes first.
        del model
        errors = compare_with_upstream(expected, encoder_chunks(paths["model"], sizes, features, prompt))
    measured = ", ".join(f"{error:.1e}" for error in errors)
    print(
        f"Upstream parity check passed: largest {ENCODED} error of consecutive chunks {measured}: {paths['model']}",
        flush=True,
    )
    return paths
