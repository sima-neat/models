"""Rewrite Fluid Speech Pro's encoder in PyTorch for one fixed audio window, with its frame cleaner block, and
export it with the predictor and the joiner.

The encoder is Parakeet TDT 0.6B v3's with one more block, the frame cleaner, which upstream's fluid_speech.py runs
on the subsampling's output before the first Conformer block. The export runs it there as a part of its own. The
encoder takes one window of log-mel features padded to a fixed length. Two more inputs carry the padding:
`padding_masks` zeroes the padded frames after each subsampling convolution and before the frame cleaner's and each
block's depthwise convolution, and `attention_bias` keeps every block's attention off the padded rows. The predictor
and the joiner are exported unchanged, as one LSTM step and one joint step.

Run with --weights weights.pth --build-profile w8a16 --output-dir graphs.
"""

from __future__ import annotations

import argparse
import gc
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from model_registry.compile_script import component_parameters
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version

MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_ID = "model"

SAMPLE_RATE = 16000
# Audio samples per log-mel frame.
HOP_LENGTH = 160
MEL_BINS = 128
# Log-mel frames per row after each of the encoder's three subsampling convolutions.
SUBSAMPLING_STRIDES = (2, 4, 8)
ENCODED_SIZE = 640
# The three mask segments of padding_masks, and attention_bias, are each padded to a multiple of this many values.
MASK_ALIGNMENT = 16
# Added to the attention scores of padded rows. Their softmax weight is then zero, and the value stays finite
# in BF16, which float("-inf") does not.
MASKED_ATTENTION_BIAS = -10000.0

INPUTS = ("features", "padding_masks", "attention_bias")
OUTPUT = "encoded"
PREDICTOR_INPUTS = ("token", "hidden", "cell")
PREDICTOR_OUTPUTS = ("prediction", "next_hidden", "next_cell")
JOINER_INPUTS = ("encoder_frame", "predictor_output")
JOINER_OUTPUTS = ("token_logits", "duration_logits")
# The graphs prepare_model writes: the compiled component, then the two the CPU runs.
GRAPHS = {COMPONENT_ID: "model.onnx", "predictor": "predictor.onnx", "joiner": "joiner.onnx"}
WINDOW_PARAMETERS = ("left_seconds", "chunk_seconds", "right_seconds")
BUNDLE_ENTRIES = {"state_dict", "assets", "frontend", "frame_cleaner"}
TOKENIZER_FILE = "tokenizer.json"
PROCESSOR_FILE = "processor_config.json"
FRONTEND_FILE = "frontend.npz"
RUNTIME_CONFIG_FILE = "runtime_config.json"
RUNTIME_FILES = (TOKENIZER_FILE, PROCESSOR_FILE, FRONTEND_FILE, RUNTIME_CONFIG_FILE)
# The ONNX IR version every exported part and the joined encoder declare.
IR_VERSION = 8

SEEDS = range(440, 443)
# The largest difference the encoder check allows. With ONNX Runtime on an arm64 macOS CPU, the exported encoder
# measured at most 6.3e-4 from upstream on the seeded windows in verbatim mode, and 2.5e-4 in clean mode.
ENCODER_ATOL, ENCODER_RTOL = 3e-3, 2e-4


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported Fluid Speech Pro source: {message}")


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


@dataclass(frozen=True)
class Window:
    """The encoder's fixed audio window, and every size that follows from it.

    Each call reads `left_seconds` of earlier audio, `chunk_seconds` of new audio and `right_seconds` of
    lookahead, and its text comes from the rows of the new audio.
    """

    left_seconds: int
    chunk_seconds: int
    right_seconds: int

    @classmethod
    def from_parameters(cls, parameters: dict[str, Any]) -> Window:
        """The window a build profile's component parameters in model.yaml declare."""
        values = [parameters.get(name) for name in WINDOW_PARAMETERS]
        _require(
            all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in values)
            and bool(values[1]),
            f"the build parameters {WINDOW_PARAMETERS} must be whole seconds with a chunk of at least 1, "
            f"found {values}",
        )
        return cls(*values)

    @property
    def mel_frames(self) -> int:
        return (self.left_seconds + self.chunk_seconds + self.right_seconds) * SAMPLE_RATE // HOP_LENGTH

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
        return dict(
            zip(INPUTS, ([1, 1, self.mel_frames, MEL_BINS], [1, 1, masks, 1], [1, 1, 1, bias]), strict=True)
        )

    @property
    def output_shape(self) -> list[int]:
        return [1, self.encoded_frames, ENCODED_SIZE]


def padding_inputs(window: Window, valid_mel_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """padding_masks and attention_bias for a window whose first `valid_mel_frames` log-mel frames hold audio."""
    shapes = window.input_shapes
    masks = np.zeros(shapes["padding_masks"], np.float32)
    for stride, offset, frames in zip(SUBSAMPLING_STRIDES, window.mask_offsets, window.stage_frames, strict=True):
        masks[:, :, offset : offset + min(_ceil_div(valid_mel_frames, stride), frames)] = 1
    bias = np.zeros(shapes["attention_bias"], np.float32)
    bias[..., _ceil_div(valid_mel_frames, SUBSAMPLING_STRIDES[-1]) :] = MASKED_ATTENTION_BIAS
    return masks, bias


def upstream_frame_cleaner(frame_cleaner: dict[str, Any]) -> Any:
    """Upstream's frame cleaner block from fluid_speech.py, with the tensors and kernel size the bundle holds.

    It adds to its input a LayerNorm, a projection, a depthwise convolution over rows, a GELU and a projection back.
    """
    from torch import nn

    weights, kernel_size = frame_cleaner["state_dict"], frame_cleaner["kernel_size"]
    size, width = weights["down.weight"].shape

    class FrameCleaner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(width)
            self.down = nn.Linear(width, size)
            self.mix = nn.Conv1d(size, size, kernel_size, padding=kernel_size // 2, groups=size)
            self.up = nn.Linear(size, width)

        def forward(self, x: Any) -> Any:
            h = self.down(self.ln(x)).transpose(1, 2)
            return x + self.up(nn.functional.gelu(self.mix(h)).transpose(1, 2))

    cleaner = FrameCleaner()
    cleaner.load_state_dict(weights, strict=True)
    return cleaner.eval()


def encoder_parts(model: Any, window: Window, cleaner: Any) -> tuple[Any, Any, list[Any], Any]:
    """The rewritten encoder as the parts export_encoder exports: the subsampling, the frame cleaner `cleaner` with
    the padding masks, each block, and the projection."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    encoder = model.encoder
    frames = window.encoded_frames
    offsets, lengths = window.mask_offsets, window.stage_frames

    class Subsampling(nn.Module):
        """Upstream's subsampling with the padding masks as an input, and its Flatten and Linear as one Conv."""

        def __init__(self) -> None:
            super().__init__()
            self.layers = encoder.subsampling.layers
            linear = encoder.subsampling.linear
            channels = self.layers[0].out_channels
            # Upstream flattens channels then frequency before its Linear. A Conv whose kernel spans the
            # frequency axis reads the same values in the same order.
            self.register_buffer("weight", linear.weight.detach().reshape(linear.out_features, channels, 1, -1))
            self.register_buffer("bias", linear.bias.detach())
            self.scale = encoder.input_scale

        def forward(self, features: torch.Tensor, padding_masks: torch.Tensor) -> torch.Tensor:
            hidden = features
            stage = -1
            for layer in self.layers:
                hidden = layer(hidden)
                if not isinstance(layer, nn.Conv2d):
                    continue
                if layer.stride != (1, 1):
                    stage += 1
                # Upstream masks after every convolution. A depthwise one is followed by a pointwise one with
                # the same mask, and a pointwise output depends on its own row only, so the second mask alone
                # gives the same rows.
                if layer.groups == 1:
                    hidden = hidden * padding_masks[:, :, offsets[stage] : offsets[stage] + lengths[stage]]
            hidden = F.conv2d(hidden, self.weight, self.bias)
            return hidden.permute(0, 2, 3, 1).reshape(1, frames, -1) * self.scale

    class MaskedFrameCleaner(nn.Module):
        """Upstream's frame cleaner with the padding masks as an input."""

        def __init__(self, cleaner: nn.Module) -> None:
            super().__init__()
            self.cleaner = cleaner

        def forward(self, hidden: torch.Tensor, padding_masks: torch.Tensor) -> torch.Tensor:
            cleaner = self.cleaner
            mixed = cleaner.down(cleaner.ln(hidden)).transpose(1, 2)
            # Upstream's depthwise convolution reads zeros past the audio. A padded row holds the subsampling's
            # bias instead, so the mask zeroes it before the convolution reaches the rows that hold audio.
            mixed = mixed * padding_masks[:, :, offsets[-1] : offsets[-1] + frames, 0]
            return hidden + cleaner.up(F.gelu(cleaner.mix(mixed)).transpose(1, 2))

    class Block(nn.Module):
        """One encoder block with its attention on 4D channel-first tensors, one fused query, key and value
        projection, and each feed-forward's 0.5 residual factor folded into its last weights."""

        def __init__(self, block: nn.Module) -> None:
            super().__init__()
            self.block = block
            attention = block.self_attn
            self.heads, self.head_size = attention.config.num_attention_heads, attention.head_dim
            projections = (attention.q_proj, attention.k_proj, attention.v_proj)
            self.register_buffer(
                "qkv_weight", torch.cat([item.weight.detach() for item in projections])[:, :, None, None]
            )
            self.register_buffer(
                "qkv_bias",
                None if attention.q_proj.bias is None else torch.cat([item.bias.detach() for item in projections]),
            )
            hidden_size = attention.q_proj.in_features
            self.register_buffer("positions", encoder.encode_positions(torch.zeros(1, frames, hidden_size)))
            for name, feed_forward in (("ff1", block.feed_forward1), ("ff2", block.feed_forward2)):
                last = feed_forward.linear2
                self.register_buffer(f"{name}_weight", last.weight.detach() * 0.5)
                self.register_buffer(f"{name}_bias", None if last.bias is None else last.bias.detach() * 0.5)

        def feed_forward(self, name: str, feed_forward: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
            hidden = feed_forward.activation(feed_forward.linear1(hidden))
            return F.linear(hidden, getattr(self, f"{name}_weight"), getattr(self, f"{name}_bias"))

        def split_heads(self, values: torch.Tensor) -> torch.Tensor:
            """(1, heads * head size, 1, rows) to (1, head size, heads, rows): channel h * size + d is head h."""
            return torch.cat(values.split(self.head_size, dim=1), dim=2)

        def attention(self, hidden: torch.Tensor, attention_bias: torch.Tensor) -> torch.Tensor:
            attention = self.block.self_attn
            heads, size, positions = self.heads, self.head_size, 2 * frames - 1
            qkv = F.conv2d(hidden.transpose(1, 2).unsqueeze(2), self.qkv_weight, self.qkv_bias)
            query, key, value = [self.split_heads(item) for item in qkv.split(heads * size, dim=1)]
            content_bias = attention.bias_u.reshape(1, heads, size, 1).permute(0, 2, 1, 3)
            position_bias = attention.bias_v.reshape(1, heads, size, 1).permute(0, 2, 1, 3)
            relative_key = attention.relative_k_proj(self.positions).reshape(1, positions, heads, size)
            relative_key = relative_key.permute(0, 3, 2, 1)
            # Scores are (1, key row, head, query row), so the softmax over keys runs on the channel axis.
            content = torch.einsum("nchw,nchq->nqhw", query + content_bias, key) * attention.scaling
            relative = torch.einsum("nchw,nchq->nqhw", query + position_bias, relative_key)
            # Upstream's relative shift: pad one position, fold, and drop the first row, which moves each query
            # row's scores to its own offsets.
            shifted = F.pad(relative.permute(0, 3, 1, 2), (0, 0, 1, 0))
            shifted = shifted.reshape(1, positions + 1, frames, heads)[:, 1:]
            shifted = shifted.reshape(1, frames, positions, heads)[:, :, :frames]
            position = shifted.permute(0, 2, 3, 1) * attention.scaling
            key_bias = attention_bias[..., :frames].reshape(1, frames, 1, 1)
            weights = F.softmax(content + position + key_bias, dim=1)
            attended = torch.einsum("nchw,nqhc->nqhw", weights, value)
            attended = torch.cat(attended.split(1, dim=2), dim=1)
            projected = F.conv2d(attended, attention.o_proj.weight[:, :, None, None], attention.o_proj.bias)
            return projected.squeeze(2).transpose(1, 2)

        def forward(
            self, hidden: torch.Tensor, padding_masks: torch.Tensor, attention_bias: torch.Tensor
        ) -> torch.Tensor:
            block = self.block
            hidden = hidden + self.feed_forward("ff1", block.feed_forward1, block.norm_feed_forward1(hidden))
            hidden = hidden + self.attention(block.norm_self_att(hidden), attention_bias)
            convolution = block.conv
            gated = F.glu(convolution.pointwise_conv1(block.norm_conv(hidden).transpose(1, 2)), dim=1)
            # The bias masks keys only, so a padded row still holds values. The mask keeps them out of the
            # depthwise convolution's neighbours.
            gated = gated * padding_masks[:, :, offsets[-1] : offsets[-1] + frames, 0]
            gated = convolution.activation(convolution.norm(convolution.depthwise_conv(gated)))
            hidden = hidden + convolution.pointwise_conv2(gated).transpose(1, 2)
            hidden = hidden + self.feed_forward("ff2", block.feed_forward2, block.norm_feed_forward2(hidden))
            return block.norm_out(hidden)

    blocks = [Block(block).eval() for block in encoder.layers]
    return Subsampling().eval(), MaskedFrameCleaner(cleaner).eval(), blocks, model.encoder_projector


def decoder_parts(model: Any) -> tuple[Any, Any]:
    """The predictor as one LSTM step with its state as inputs and outputs, and the joiner with its two heads."""
    from torch import nn

    vocabulary = model.config.vocab_size

    class Predictor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = model.decoder

        def forward(self, token: Any, hidden: Any, cell: Any) -> tuple[Any, Any, Any]:
            output, (next_hidden, next_cell) = self.decoder.lstm(self.decoder.embedding(token), (hidden, cell))
            return self.decoder.decoder_projector(output), next_hidden, next_cell

    class Joiner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.joint = model.joint

        def forward(self, encoder_frame: Any, predictor_output: Any) -> tuple[Any, Any]:
            logits = self.joint(predictor_output, encoder_frame)
            return logits[..., :vocabulary], logits[..., vocabulary:]

    return Predictor().eval(), Joiner().eval()


def decoder_shapes(model: Any) -> dict[str, dict[str, list[int]]]:
    """The predictor's and the joiner's input and output shapes, in graph order."""
    config = model.config
    frame, state = [1, 1, config.decoder_hidden_size], [config.num_decoder_layers, 1, config.decoder_hidden_size]
    predictor = ([1, 1], state, state, frame, state, state)
    joiner = (frame, frame, [1, 1, config.vocab_size], [1, 1, len(config.durations)])
    return {
        "predictor": dict(zip((*PREDICTOR_INPUTS, *PREDICTOR_OUTPUTS), predictor, strict=True)),
        "joiner": dict(zip((*JOINER_INPUTS, *JOINER_OUTPUTS), joiner, strict=True)),
    }


def load_checkpoint(bundle: dict[str, Any], directory: Path) -> Any:
    """Restore the pinned checkpoint from the conversion bundle and load it through transformers, offline."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForTDT

    directory.mkdir(parents=True, exist_ok=False)
    for name, content in bundle["assets"].items():
        _require(Path(name).name == name and name.endswith(".json"), f"unexpected checkpoint file {name}")
        (directory / name).write_bytes(content.encode("utf-8"))
    save_file(bundle["state_dict"], directory / "model.safetensors", metadata={"format": "pt"})
    model = AutoModelForTDT.from_pretrained(
        directory, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    ).eval()

    config, encoder = model.config, model.config.encoder_config
    extractor = json.loads(bundle["assets"][PROCESSOR_FILE])["feature_extractor"]
    declared = {
        "sampling_rate": (extractor["sampling_rate"], SAMPLE_RATE),
        "hop_length": (extractor["hop_length"], HOP_LENGTH),
        "num_mel_bins": (encoder.num_mel_bins, MEL_BINS),
        "subsampling_factor": (encoder.subsampling_factor, SUBSAMPLING_STRIDES[-1]),
        "decoder_hidden_size": (config.decoder_hidden_size, ENCODED_SIZE),
        "num_key_value_heads": (encoder.num_key_value_heads, encoder.num_attention_heads),
        # Upstream runs the frame cleaner before its input scaling, and the export scales inside the subsampling.
        "scale_input": (encoder.scale_input, False),
    }
    for name, (found, expected) in declared.items():
        _require(found == expected, f"expected {name} {expected}, found {found}")
    return model


def export_part(module: Any, arguments: tuple, inputs: list[str], outputs: list[str], path: Path) -> Any:
    """Export one module at the shapes of its example arguments and fold its constants.

    The encoder is exported one part at a time, because one export of the whole encoder exceeds the 2 GiB an
    ONNX file holds without external data.
    """
    import onnx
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
    part = onnx.load(path)
    part.ir_version = IR_VERSION
    part, valid = simplify(part)
    if not valid:
        raise RuntimeError(f"onnxsim could not validate the simplified export of {type(module).__name__}")
    return part


def append_part(model: Any, part: Any, prefix: str, connections: dict[str, str]) -> Any:
    """Add one exported part to the joined model and return the part's graph, with its tensors renamed.

    Every tensor of the part gets the prefix, so two parts never share a name. `connections` then maps a
    prefixed input or output to the tensor of the joined model it stands for.
    """
    from onnx import compose

    graph = compose.add_prefix(part, prefix).graph
    for node in graph.node:
        for names in (node.input, node.output):
            for index, name in enumerate(names):
                names[index] = connections.get(name, name)
    for values in (graph.input, graph.output, graph.value_info):
        for value in values:
            value.name = connections.get(value.name, value.name)
    model.graph.node.extend(graph.node)
    model.graph.initializer.extend(graph.initializer)
    model.graph.value_info.extend(graph.value_info)
    return graph


def export_encoder(model: Any, window: Window, cleaner: Any, path: Path) -> None:
    """Export the rewritten encoder part by part, join the parts, and save them with their weights beside them."""
    import onnx
    import torch
    from onnx import helper

    shapes = window.input_shapes
    features = torch.zeros(shapes["features"])
    masks, bias = (torch.from_numpy(value) for value in padding_inputs(window, window.mel_frames))
    subsampling, masked_cleaner, blocks, projection = encoder_parts(model, window, cleaner)
    hidden_example = torch.zeros(1, window.encoded_frames, projection.in_features)
    joined = helper.make_model(
        helper.make_graph([], "fluid_speech_pro_encoder", [], []),
        opset_imports=[helper.make_opsetid("", onnx_opset_version())],
        ir_version=IR_VERSION,
    )
    scratch = path.with_name("part.onnx")

    def add(module: Any, arguments: tuple, inputs: list[str], output: str, prefix: str, hidden: str | None) -> str:
        """Export one part and connect it: the encoder's inputs and output by name, `hidden` to the part before."""
        connections = {prefix + name: name for name in (*INPUTS, OUTPUT)}
        if hidden is not None:
            connections[prefix + "hidden"] = hidden
        graph = append_part(joined, export_part(module, arguments, inputs, [output], scratch), prefix, connections)
        declared = {value.name for value in joined.graph.input}
        joined.graph.input.extend(value for value in graph.input if value.name in INPUTS and value.name not in declared)
        (produced,) = graph.output
        (joined.graph.output if produced.name == OUTPUT else joined.graph.value_info).append(produced)
        return produced.name

    hidden = add(subsampling, (features, masks), ["features", "padding_masks"], "next_hidden", "sub/", None)
    inputs = ["hidden", "padding_masks"]
    hidden = add(masked_cleaner, (hidden_example, masks), inputs, "next_hidden", "cleaner/", hidden)
    for index, block in enumerate(blocks):
        inputs = ["hidden", "padding_masks", "attention_bias"]
        hidden = add(block, (hidden_example, masks, bias), inputs, "next_hidden", f"b{index:02d}/", hidden)
        gc.collect()
    add(projection, (hidden_example,), ["hidden"], OUTPUT, "projection/", hidden)
    scratch.unlink()
    onnx.save_model(joined, path, save_as_external_data=True, location=path.name + ".ext")


def export_decoder(model: Any, paths: dict[str, Path]) -> None:
    """Export the predictor and the joiner, each as one self-contained file."""
    import onnx
    import torch

    shapes = decoder_shapes(model)
    predictor, joiner = decoder_parts(model)
    state = torch.zeros(shapes["predictor"]["hidden"])
    frame = torch.zeros(shapes["joiner"]["encoder_frame"])
    token = torch.tensor([[model.config.blank_token_id]])
    for name, module, arguments, inputs, outputs in (
        ("predictor", predictor, (token, state, state), PREDICTOR_INPUTS, PREDICTOR_OUTPUTS),
        ("joiner", joiner, (frame, frame), JOINER_INPUTS, JOINER_OUTPUTS),
    ):
        onnx.save_model(export_part(module, arguments, list(inputs), list(outputs), paths[name]), paths[name])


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


def runtime_config(model: Any, window: Window) -> dict[str, Any]:
    """What an application needs beside the files to run the package: the window, its sizes and the decoder's."""
    shapes = window.input_shapes
    return {
        "sample_rate": SAMPLE_RATE,
        "hop_length": HOP_LENGTH,
        **{name: getattr(window, name) for name in WINDOW_PARAMETERS},
        "mel_frames": window.mel_frames,
        "encoded_frames": window.encoded_frames,
        "subsampling_factor": SUBSAMPLING_STRIDES[-1],
        "padding_mask_segments": [
            {"stride": stride, "offset": offset, "frames": frames}
            for stride, offset, frames in zip(
                SUBSAMPLING_STRIDES, window.mask_offsets, window.stage_frames, strict=True
            )
        ],
        "masked_attention_bias": MASKED_ATTENTION_BIAS,
        # Each encoder tensor as the Model API takes or returns it: FP32, and a 4D tensor channels last.
        "inputs": [{"name": name, "shape": [shape[0], *shape[2:], shape[1]]} for name, shape in shapes.items()],
        "outputs": [{"name": OUTPUT, "shape": window.output_shape}],
        "blank_token_id": model.config.blank_token_id,
        "max_symbols_per_step": model.config.max_symbols_per_step,
        "predictor_state_shape": decoder_shapes(model)["predictor"]["hidden"],
    }


def write_runtime_files(bundle: dict[str, Any], model: Any, window: Window, directory: Path) -> None:
    """Write the files the CPU steps read: the tokenizer, the processor configuration, the log-mel frontend
    arrays, and the runtime configuration."""
    for name in (TOKENIZER_FILE, PROCESSOR_FILE):
        (directory / name).write_bytes(bundle["assets"][name].encode("utf-8"))
    np.savez(directory / FRONTEND_FILE, **{name: array.numpy() for name, array in bundle["frontend"].items()})
    (directory / RUNTIME_CONFIG_FILE).write_text(json.dumps(runtime_config(model, window), indent=2) + "\n")


def _session(path: Path) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    # The check measures each graph as written, without ONNX Runtime's own rewrites.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def parity_windows(window: Window) -> list[int]:
    """Valid log-mel frames of each seeded window: a full one, a recording's first one, and one that ends
    between two encoder rows."""
    first = (window.chunk_seconds + window.right_seconds) * SAMPLE_RATE // HOP_LENGTH
    return [window.mel_frames, first, first - SUBSAMPLING_STRIDES[-1] // 2 - 1]


def upstream_encoded(model: Any, cleaner: Any, features: np.ndarray) -> np.ndarray:
    """The upstream encoder's output for the log-mel frames `features` alone, without padding.

    Upstream's frame cleaner `cleaner` runs as fluid_speech.py attaches it to NeMo's subsampling: a forward hook,
    here on transformers' subsampling, that replaces the subsampling's output with the cleaner's. The output
    therefore depends on none of the export's rewrites.
    """
    import torch

    hook = model.encoder.subsampling.register_forward_hook(lambda module, inputs, output: cleaner(output))
    try:
        with torch.inference_mode():
            return model.get_audio_features(torch.from_numpy(features)).pooler_output.numpy()
    finally:
        hook.remove()


def compare_with_upstream(paths: dict[str, Path], model: Any, cleaner: Any, window: Window) -> float:
    """Compare the exported graphs with the upstream model on seeded inputs; the encoder's largest difference."""
    import torch

    encoder = _session(paths[COMPONENT_ID])
    largest = 0.0
    for seed, valid in zip(SEEDS, parity_windows(window), strict=True):
        features = np.random.default_rng(seed).normal(size=(1, window.mel_frames, MEL_BINS)).astype(np.float32)
        features[:, valid:] = 0
        masks, bias = padding_inputs(window, valid)
        rows = _ceil_div(valid, SUBSAMPLING_STRIDES[-1])
        expected = upstream_encoded(model, cleaner, features[:, :valid])
        (actual,) = encoder.run([OUTPUT], dict(zip(INPUTS, (features[:, None], masks, bias), strict=True)))
        # The decoder reads only the rows that hold audio.
        np.testing.assert_allclose(actual[:, :rows], expected, atol=ENCODER_ATOL, rtol=ENCODER_RTOL)
        largest = max(largest, float(np.max(np.abs(actual[:, :rows] - expected))))
    del encoder

    rng = np.random.default_rng(SEEDS.start)
    shapes = decoder_shapes(model)
    token = rng.integers(0, model.config.vocab_size, size=(1, 1))
    state = np.zeros(shapes["predictor"]["hidden"], np.float32)
    frame = rng.normal(size=shapes["joiner"]["encoder_frame"]).astype(np.float32)
    with torch.inference_mode():
        # Without a cache the upstream predictor starts from the zero state.
        prediction = model.decoder(torch.from_numpy(token))
        logits = model.joint(prediction, torch.from_numpy(frame)).numpy()
    predictor_inputs = dict(zip(PREDICTOR_INPUTS, (token, state, state), strict=True))
    (predicted,) = _session(paths["predictor"]).run(["prediction"], predictor_inputs)
    np.testing.assert_allclose(predicted, prediction.numpy(), atol=1e-4, rtol=1e-4)
    heads = _session(paths["joiner"]).run(None, dict(zip(JOINER_INPUTS, (frame, predicted), strict=True)))
    np.testing.assert_allclose(np.concatenate(heads, axis=-1), logits, atol=1e-4, rtol=1e-4)
    return largest


def prepare_model(source: Path, output_dir: Path, window: Window) -> dict[str, Path]:
    """Export the rewritten encoder, the predictor and the joiner from the conversion bundle, write the runtime
    files beside them, and check the graphs against the upstream model."""
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    bundle = torch.load(source, map_location="cpu", weights_only=True)
    _require(set(bundle) == BUNDLE_ENTRIES, f"the bundle holds {sorted(bundle)}, expected {sorted(BUNDLE_ENTRIES)}")
    paths = {name: output_dir / filename for name, filename in GRAPHS.items()}
    with tempfile.TemporaryDirectory(dir=output_dir, prefix="checkpoint-") as checkpoint:
        model = load_checkpoint(bundle, Path(checkpoint) / "checkpoint")
        del bundle["state_dict"]
        cleaner = upstream_frame_cleaner(bundle["frame_cleaner"])
        with torch.inference_mode():
            export_encoder(model, window, cleaner, paths[COMPONENT_ID])
            export_decoder(model, paths)
        validate_graph(paths[COMPONENT_ID], window.input_shapes, {OUTPUT: window.output_shape})
        for name, shapes in decoder_shapes(model).items():
            inputs = PREDICTOR_INPUTS if name == "predictor" else JOINER_INPUTS
            validate_graph(
                paths[name],
                {key: shape for key, shape in shapes.items() if key in inputs},
                {key: shape for key, shape in shapes.items() if key not in inputs},
            )
        write_runtime_files(bundle, model, window, output_dir)
        largest = compare_with_upstream(paths, model, cleaner, window)
    print(
        f"Upstream PyTorch/ONNX check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest encoder difference {largest:.2e}: {paths[COMPONENT_ID]}"
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="weights.pth from convert.py")
    parser.add_argument("--build-profile", required=True, help="the profile whose window model.yaml declares")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    window = Window.from_parameters(component_parameters(MODEL_DIR, args.build_profile, COMPONENT_ID))
    prepare_model(args.weights.resolve(), args.output_dir.resolve(), window)


if __name__ == "__main__":
    main()
