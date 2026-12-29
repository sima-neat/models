"""Rebuild Mask2Former Swin-T from its pinned checkpoint as the sixteen graphs the compiler maps to the MLA.

The model has three parts. The backbone (Swin-T) turns a 384x384 image into four feature maps, at 1/4 to 1/32 of the
input. The pixel decoder turns them into mask features at 1/4 and three multi-scale feature maps, at 1/32, 1/16 and
1/8. The transformer decoder predicts, for each of 100 queries, class logits over the 80 COCO classes plus "no
object", and mask logits at 1/4 of the input.

Each part holds transformers' weights, rearranged so that every tensor is 4D with batch 1:

- Linear layers run as 1x1 convolutions, and LayerNorm normalizes over the channel axis.
- Attention is an einsum over q and k [1, head_dim, heads, tokens], with scores [1, keys, heads, queries] and the
  softmax on axis 1. The query, key and value convolutions' output channels and the output convolution's input
  channels are permuted so that channel d * heads + h is head h's d-th channel, as the 4D reshape groups them.
- The backbone keeps features as [1, C, H, W]. transformers batches the windows (batch = windows x heads), which the
  MLA cannot run. Here a window partition is a Reshape, a Transpose of the last two axes and a Reshape, to
  [1, C, windows, 49], each window's tokens column-major, and heads and windows share one axis. The
  relative-position bias and the shifted-window mask are one constant added to the scores, and the cyclic shift is
  Slice and Concat.
- The pixel decoder keeps the three scales' tokens as [1, 256, 1, tokens]. Sampling offsets come from two 1x1
  convolutions (x and y), pre-scaled by 2 / scale size, so that a grid coordinate is one convolution plus the
  token's constant reference coordinate 2 * ref - 1. The attention weights' convolution emits channel
  point * heads + head, so that a channel-axis softmax over [1, 12, 8, tokens] normalizes each head's 12 points.
  Each head samples each scale with one GridSample [1, 32, S, S] over a grid [1, tokens, 4, 2]. The compiler
  handles S up to TILE, so a larger scale is sampled as two by two overlapping tiles (sample_bilinear). The sine
  position embedding, the level embeddings and the reference points are constants of the input size. GroupNorm is
  written out over [1, groups, channels per group x H, W].
- The transformer decoder keeps the queries as [1, 256, 1, 100]. transformers bilinearly resizes each query's mask
  logits to the scale and masks keys where sigmoid(logit) < 0.5, unmasking a query whose every key is masked.
  Resizing is linear, so the logits are the einsum of the mask embedding with the mask features resized once per
  scale, already in the scores' [1, keys, 1, queries] layout. The mask is a bias of -BIAS where logit < 0, through a
  steep clip ramp, and a reduce-max over keys zeroes it for a fully masked query. The final masks come from the
  same einsum with its operands swapped, [1, 100, 1, H x W], reshaped to [1, 100, H, W].

The parts compile as sixteen components, because compiled whole the backbone needs more memory than a CI compile
runner has, and so does a single deformable attention layer once the compiler's check simulation is counted:

- backbone_0 runs stages 1 and 2 and backbone_1 stages 3 and 4.
- Each of the pixel decoder's six deformable layers runs as two components. pixel_decoder_{2i} runs heads 0-3 of
  layer i and returns their share of the attention output projection (partial{i}). pixel_decoder_{2i+1} runs heads
  4-7, adds that share and completes the layer (tokens{i}). pixel_decoder_0 also projects the feature maps to
  tokens (embedded), and pixel_decoder_12 builds the 1/4 level and the mask features.
- transformer_decoder takes the mask features and the last layer's tokens as the multi-scale features.

INTERFACES names every component's inputs and outputs. Each component input takes the earlier component output of
the same name. convert.py calls prepare_model on the checkpoint and compares the graphs with transformers.
compile.py compiles the published graphs and imports only names and interfaces from here.
"""

import functools

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version

IMAGE_SIZE = 384
# The checkpoint's architecture, which load_checkpoint checks against its config.json.
PATCH_SIZE = 4
EMBED_DIM = 96
STAGES = 4
HIDDEN = 256
QUERIES = 100
CLASSES = 80
PIXEL_LAYERS = 6
# The backbone's second component starts at this stage (0-based).
SPLIT_STAGE = 2
STAGE_INPUT = f"stage{SPLIT_STAGE + 1}_input"
MASK_SIZE = IMAGE_SIZE // PATCH_SIZE
# The backbone's feature maps, from 1/4 to 1/32 of the input.
BACKBONE_SHAPES = [[1, EMBED_DIM * 2**stage, MASK_SIZE // 2**stage, MASK_SIZE // 2**stage] for stage in range(STAGES)]
# The sizes of the three multi-scale feature maps, from 1/32 to 1/8, which is the order of their tokens.
SCALE_SIZES = [shape[2] for shape in BACKBONE_SHAPES[:0:-1]]
TOKEN_SHAPE = [1, HIDDEN, 1, sum(size * size for size in SCALE_SIZES)]
MASK_FEATURES_SHAPE = [1, HIDDEN, MASK_SIZE, MASK_SIZE]
# The largest feature map the compiler samples with one GridSample.
TILE = 25
# The masked attention's bias is -BIAS on a masked key. RAMP is the slope of the clip that turns a mask logit's
# sign into 0 or 1.
RAMP, BIAS = 1e4, 1e4


def _interfaces():
    """Every component's input and output shapes by tensor name, in the order the components run."""
    features = {f"features{stage}": shape for stage, shape in enumerate(BACKBONE_SHAPES)}
    early, late = list(features)[:SPLIT_STAGE], list(features)[SPLIT_STAGE:]
    interfaces = {
        "backbone_0": {
            "inputs": {"image": [1, 3, IMAGE_SIZE, IMAGE_SIZE]},
            # The stage input is the previous stage's output after patch merging, which has the stage's shape.
            "outputs": {**{name: features[name] for name in early}, STAGE_INPUT: BACKBONE_SHAPES[SPLIT_STAGE]},
        },
        "backbone_1": {
            "inputs": {STAGE_INPUT: BACKBONE_SHAPES[SPLIT_STAGE]},
            "outputs": {name: features[name] for name in late},
        },
    }
    tokens = "embedded"
    for layer in range(PIXEL_LAYERS):
        partial, completed = f"partial{layer}", f"tokens{layer}"
        interfaces[f"pixel_decoder_{2 * layer}"] = {
            "inputs": {tokens: TOKEN_SHAPE},
            "outputs": {partial: TOKEN_SHAPE},
        }
        interfaces[f"pixel_decoder_{2 * layer + 1}"] = {
            "inputs": {tokens: TOKEN_SHAPE, partial: TOKEN_SHAPE},
            "outputs": {completed: TOKEN_SHAPE},
        }
        tokens = completed
    # The first pixel decoder component also projects the three lower-resolution feature maps to tokens.
    interfaces["pixel_decoder_0"] = {
        "inputs": {name: features[name] for name in list(features)[1:]},
        "outputs": {"embedded": TOKEN_SHAPE, "partial0": TOKEN_SHAPE},
    }
    interfaces[f"pixel_decoder_{2 * PIXEL_LAYERS}"] = {
        "inputs": {tokens: TOKEN_SHAPE, "features0": features["features0"]},
        # Only the mask features: the compiler gives each independent output branch its own MLA segment.
        "outputs": {"mask_features": MASK_FEATURES_SHAPE},
    }
    interfaces["transformer_decoder"] = {
        "inputs": {"mask_features": MASK_FEATURES_SHAPE, tokens: TOKEN_SHAPE},
        "outputs": {
            # Class logits per query, classes along the channels.
            "class_logits": [1, CLASSES + 1, 1, QUERIES],
            "mask_logits": [1, QUERIES, MASK_SIZE, MASK_SIZE],
        },
    }
    return interfaces


INTERFACES = _interfaces()
COMPONENTS = list(INTERFACES)
# What loading the checkpoint reports: it lacks the Swin classifier's final LayerNorm, which the backbone never
# uses (it normalizes each feature map with its own hidden_states_norms), and holds relative_position_index buffers
# that transformers rebuilds itself.
SWIN = "model.pixel_level_module.encoder.swin"
MISSING_KEYS = {f"{SWIN}.layernorm.weight", f"{SWIN}.layernorm.bias"}
REBUILT_BUFFER = ".relative_position_index"


def _require(condition, message):
    if not condition:
        raise ValueError(f"Unsupported Mask2Former checkpoint: {message}")


def load_checkpoint(config_file):
    """transformers' Mask2Former from the checkpoint whose config.json this is, in eval mode. Fails on a loading
    difference other than the two expected ones, and on an architecture other than the one INTERFACES declares."""
    from transformers import Mask2FormerForUniversalSegmentation

    model, info = Mask2FormerForUniversalSegmentation.from_pretrained(
        config_file.parent, local_files_only=True, output_loading_info=True
    )
    unexpected = {key for key in info["unexpected_keys"] if not key.endswith(REBUILT_BUFFER)}
    _require(
        set(info["missing_keys"]) == MISSING_KEYS and not unexpected and not info["mismatched_keys"],
        f"loading reported {info}",
    )
    config, backbone = model.config, model.config.backbone_config
    declared = {
        "num_labels": (config.num_labels, CLASSES),
        "num_queries": (config.num_queries, QUERIES),
        "hidden_dim": (config.hidden_dim, HIDDEN),
        "feature_size": (config.feature_size, HIDDEN),
        "mask_feature_size": (config.mask_feature_size, HIDDEN),
        "encoder_layers": (config.encoder_layers, PIXEL_LAYERS),
        "backbone patch_size": (backbone.patch_size, PATCH_SIZE),
        "backbone embed_dim": (backbone.embed_dim, EMBED_DIM),
        "backbone stages": (len(backbone.depths), STAGES),
    }
    different = {name: found for name, (found, expected) in declared.items() if found != expected}
    _require(not different, f"surgery.py declares another architecture than its config.json: {different}")
    return model.eval()


def channel_layer_norm(x, norm):
    """norm, a LayerNorm over the last axis, applied over the channel axis of [1, C, H, W]."""
    import torch

    centred = x - x.mean(dim=1, keepdim=True)
    variance = (centred * centred).mean(dim=1, keepdim=True)
    return centred / torch.sqrt(variance + norm.eps) * norm.weight.view(1, -1, 1, 1) + norm.bias.view(1, -1, 1, 1)


def group_norm(x, norm):
    """norm, a GroupNorm, written out over [1, groups, channels per group x H, W]."""
    import torch

    _, channels, height, width = x.shape
    grouped = x.reshape(1, norm.num_groups, channels // norm.num_groups * height, width)
    centred = grouped - grouped.mean(dim=(2, 3), keepdim=True)
    variance = (centred * centred).mean(dim=(2, 3), keepdim=True)
    grouped = centred / torch.sqrt(variance + norm.eps)
    return grouped.reshape(1, channels, height, width) * norm.weight.view(1, -1, 1, 1) + norm.bias.view(1, -1, 1, 1)


def conv_from_linear(linear, out_order=None, in_order=None):
    """A Linear layer as a 1x1 convolution, with its output or input channels reordered."""
    import torch

    weight = linear.weight.detach()
    bias = linear.bias.detach() if linear.bias is not None else None
    if out_order is not None:
        weight, bias = weight[out_order], (bias[out_order] if bias is not None else None)
    if in_order is not None:
        weight = weight[:, in_order]
    conv = torch.nn.Conv2d(weight.shape[1], weight.shape[0], 1, bias=bias is not None)
    conv.weight.data = weight[:, :, None, None].clone()
    if bias is not None:
        conv.bias.data = bias.clone()
    return conv


def head_major_to_dim_major(channels, heads):
    """The channel order of the 4D attention: new channel d * heads + h takes transformers' channel
    h * head_dim + d."""
    import torch

    head_dim = channels // heads
    return torch.tensor([h * head_dim + d for d in range(head_dim) for h in range(heads)])


def window_tokens(size):
    """Each token's (row, column) within a window, in this layout's column-major order."""
    return [(row, column) for column in range(size) for row in range(size)]


def swin_backbone(backbone):
    """transformers' SwinBackbone with features as [1, C, H, W] and the windows on the heads' axis."""
    import torch
    import torch.nn.functional as F

    class Block(torch.nn.Module):
        def __init__(self, layer, resolution):
            super().__init__()
            attention = layer.attention
            channels = attention.q_proj.in_features
            heads = attention.num_attention_heads
            # SwinBackbone runs with always_partition: the window and shift are never clamped to the feature size.
            window, shift = layer.window_size, layer.shift_size
            padded = -(-resolution // window) * window
            self.channels, self.heads, self.window, self.shift = channels, heads, window, shift
            self.resolution, self.padded = resolution, padded
            self.windows = (padded // window) ** 2
            order = head_major_to_dim_major(channels, heads)
            self.norm1, self.norm2 = layer.layernorm_before, layer.layernorm_after
            self.q = conv_from_linear(attention.q_proj, out_order=order)
            self.q.weight.data *= attention.scaling
            if self.q.bias is not None:
                self.q.bias.data *= attention.scaling
            self.k = conv_from_linear(attention.k_proj, out_order=order)
            self.v = conv_from_linear(attention.v_proj, out_order=order)
            self.o = conv_from_linear(attention.o_proj, in_order=order)
            self.fc1, self.fc2 = conv_from_linear(layer.mlp.fc1), conv_from_linear(layer.mlp.fc2)
            self.register_buffer("bias", self._bias(attention))

        def _bias(self, attention):
            """[1, keys, heads x windows, queries]: the relative-position bias plus the shift mask, which is -100
            between tokens of different regions."""
            window, heads, windows = self.window, self.heads, self.windows
            count = window * window
            table = attention.relative_position_bias.relative_position_bias_table.detach().numpy()
            tokens = window_tokens(window)
            index = np.array(
                [
                    [
                        (query_row - key_row + window - 1) * (2 * window - 1) + (query_column - key_column + window - 1)
                        for (key_row, key_column) in tokens
                    ]
                    for (query_row, query_column) in tokens
                ]
            )
            relative = table[index]  # [queries, keys, heads]
            mask = np.zeros((windows, count, count), np.float32)
            if self.shift:
                padded, shift = self.padded, self.shift

                def region(position):
                    return int(position >= padded - window) + int(position >= padded - shift)

                per_axis = padded // window
                for window_index in range(windows):
                    window_row, window_column = divmod(window_index, per_axis)
                    labels = np.array(
                        [
                            region(window_row * window + row) * 3 + region(window_column * window + column)
                            for (row, column) in tokens
                        ]
                    )
                    mask[window_index] = np.where(labels[:, None] != labels[None, :], -100.0, 0.0)
            combined = relative.transpose(2, 0, 1)[:, None] + mask[None]  # [heads, windows, queries, keys]
            combined = combined.reshape(heads * windows, count, count).transpose(2, 0, 1)
            return torch.from_numpy(np.ascontiguousarray(combined[None], np.float32))

        def partition(self, x):
            channels, padded, window = self.channels, self.padded, self.window
            x = x.reshape(1, channels * (padded // window), window, padded).transpose(2, 3)
            return x.reshape(1, channels, self.windows, window * window)  # token = column * window + row

        def reverse(self, x):
            channels, padded, window = self.channels, self.padded, self.window
            x = x.reshape(1, channels * (padded // window), padded, window).transpose(2, 3)
            return x.reshape(1, channels, padded, padded)

        def roll(self, x, amount):
            """torch.roll by -amount on both spatial axes (amount < 0 rolls back), as Slice and Concat."""
            if not amount:
                return x
            amount %= self.padded
            x = torch.cat([x[:, :, amount:], x[:, :, :amount]], 2)
            return torch.cat([x[:, :, :, amount:], x[:, :, :, :amount]], 3)

        def forward(self, x):
            shortcut = x
            y = channel_layer_norm(x, self.norm1)
            pad = self.padded - self.resolution
            if pad:
                y = F.pad(y, (0, pad, 0, pad))
            y = self.partition(self.roll(y, self.shift))
            head_dim = self.channels // self.heads
            q = self.q(y).reshape(1, head_dim, self.heads * self.windows, -1)
            k = self.k(y).reshape(1, head_dim, self.heads * self.windows, -1)
            v = self.v(y).reshape(1, head_dim, self.heads * self.windows, -1)
            scores = torch.einsum("nchw,nchq->nqhw", q, k) + self.bias
            out = torch.einsum("nchw,nqhc->nqhw", scores.softmax(dim=1), v)
            y = self.o(out.reshape(1, self.channels, self.windows, -1))
            y = self.roll(self.reverse(y), -self.shift)
            if pad:
                y = y[:, :, : self.resolution, : self.resolution]
            x = shortcut + y
            return x + self.fc2(F.gelu(self.fc1(channel_layer_norm(x, self.norm2))))

    class Merge(torch.nn.Module):
        """transformers' patch merging: the 2x2 neighbours as channel blocks (row 0 col 0, row 1 col 0, row 0
        col 1, row 1 col 1), LayerNorm, then the reduction."""

        def __init__(self, merging):
            super().__init__()
            self.norm = merging.norm
            self.reduction = conv_from_linear(merging.reduction)

        def forward(self, x):
            parts = [x[:, :, row::2, column::2] for column in range(2) for row in range(2)]
            return self.reduction(channel_layer_norm(torch.cat(parts, 1), self.norm))

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            swin = backbone.swin
            self.patch = swin.embeddings.patch_embeddings.projection
            self.patch_norm = swin.embeddings.norm
            resolution = IMAGE_SIZE // self.patch.stride[0]
            self.stages, self.merges, self.out_norms = (torch.nn.ModuleList() for _ in range(3))
            for index, stage in enumerate(swin.encoder.layers):
                self.stages.append(torch.nn.Sequential(*(Block(layer, resolution) for layer in stage.blocks)))
                self.merges.append(Merge(stage.downsample) if stage.downsample is not None else torch.nn.Identity())
                self.out_norms.append(backbone.hidden_states_norms[backbone.out_features[index]])
                resolution //= 2

        def _stages(self, x, indices):
            features = []
            for index in indices:
                x = self.stages[index](x)
                features.append(channel_layer_norm(x, self.out_norms[index]))
                x = self.merges[index](x)
            return features, x

        def start(self, image):
            """Patch embedding and the stages before SPLIT_STAGE: their feature maps, and the next stage's input."""
            embedded = channel_layer_norm(self.patch(image), self.patch_norm)
            features, x = self._stages(embedded, range(SPLIT_STAGE))
            return (*features, x)

        def finish(self, x):
            """The stages from SPLIT_STAGE on: their feature maps."""
            return tuple(self._stages(x, range(SPLIT_STAGE, len(self.stages)))[0])

    return Backbone()


def sample_bilinear(value, x, y):
    """grid_sample(value, [x, y]) with align_corners=False and zero padding, for value [1, C, S, S] and x, y
    [1, tokens, points, 1].

    Up to TILE, one GridSample. Larger (up to 2 * TILE - 2), two tiles per axis covering pixels [0, TILE - 1] and
    [S - TILE, S - 1]. A sample with pixel coordinate px reads pixels floor(px) and floor(px) + 1, so tile 0 is exact
    for px < TILE - 1 and tile 1 for px >= S - TILE, and blending them with a weight that ramps from 1 to 0 across
    [S - TILE, TILE - 1] is exact everywhere. Zero padding is kept because each tile's outer edge is the map's edge.
    """
    import torch
    import torch.nn.functional as F

    def grid_sample(source, grid_x, grid_y):
        grid = torch.cat([grid_x, grid_y], 3)
        return F.grid_sample(source, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    size = value.shape[-1]
    if size <= TILE:
        return grid_sample(value, x, y)
    starts = (0, size - TILE)
    low, high = size - TILE, TILE - 1

    def axis(coordinate):
        pixel = coordinate * (size / 2) + (size - 1) / 2
        first_weight = torch.clamp((high - pixel) / (high - low), 0, 1)
        # Tile coordinate of the same point: (2 * (pixel - start) + 1) / TILE - 1.
        coordinates = [coordinate * (size / TILE) + ((size - 1 - 2 * start) + 1) / TILE - 1 for start in starts]
        return coordinates, (first_weight, 1 - first_weight)

    (tile_x, weight_x), (tile_y, weight_y) = axis(x), axis(y)
    out = 0
    for row, start_y in enumerate(starts):
        for column, start_x in enumerate(starts):
            tile = value[:, :, start_y : start_y + TILE, start_x : start_x + TILE]
            sampled = grid_sample(tile, tile_x[column], tile_y[row])
            out = out + sampled * (weight_x[column] * weight_y[row]).permute(0, 3, 1, 2)
    return out


def pixel_decoder(decoder):
    """transformers' Mask2Former pixel decoder with the three scales' tokens as [1, HIDDEN, 1, tokens] and each
    head's deformable sampling as GridSample."""
    import torch
    import torch.nn.functional as F

    class DeformableLayer(torch.nn.Module):
        def __init__(self, layer, shapes, reference):
            super().__init__()
            attention = layer.self_attn
            heads, levels, points = attention.n_heads, attention.n_levels, attention.n_points
            self.heads, self.levels, self.points, self.shapes = heads, levels, points, shapes
            # transformers' offsets channel ((head * levels + level) * points + point) * 2 + xy; ours per axis:
            # (head * levels + level) * points + point, pre-scaled by 2 / that level's size along the axis.
            for xy, name in ((0, "offset_x"), (1, "offset_y")):
                order = torch.arange(heads * levels * points) * 2 + xy
                conv = conv_from_linear(attention.sampling_offsets, out_order=order)
                scale = torch.tensor(
                    [2.0 / shapes[(channel // points) % levels][1 - xy] for channel in range(heads * levels * points)]
                )
                conv.weight.data *= scale.view(-1, 1, 1, 1)
                conv.bias.data *= scale
                setattr(self, name, conv)
            # transformers' weight channel head * (levels * points) + level * points + point; ours
            # (level * points + point) * heads + head.
            per_head = levels * points
            order = torch.tensor([head * per_head + index for index in range(per_head) for head in range(heads)])
            self.weights = conv_from_linear(attention.attention_weights, out_order=order)
            self.value = conv_from_linear(attention.value_proj)
            self.output = conv_from_linear(attention.output_proj)
            self.norm1, self.norm2 = layer.self_attn_layer_norm, layer.final_layer_norm
            self.fc1, self.fc2 = conv_from_linear(layer.fc1), conv_from_linear(layer.fc2)
            self.register_buffer("ref_x", (2 * reference[:, 0] - 1).view(1, 1, 1, -1))
            self.register_buffer("ref_y", (2 * reference[:, 1] - 1).view(1, 1, 1, -1))

        def attend(self, h, positioned, selected):
            """The selected heads' share of the attention output projection, without its bias. The projection is
            linear over the concatenated heads, so the shares of all heads add up to it."""
            heads, levels, points = self.heads, self.levels, self.points
            tokens = h.shape[-1]
            value = self.value(h)  # [1, HIDDEN, 1, tokens]
            grid_x = self.offset_x(positioned) + self.ref_x  # [1, heads * levels * points, 1, tokens]
            grid_y = self.offset_y(positioned) + self.ref_y
            weights = self.weights(positioned).reshape(1, levels * points, heads, tokens).softmax(dim=1)
            head_dim = value.shape[1] // heads
            sizes = [height * width for height, width in self.shapes]
            starts = [sum(sizes[:level]) for level in range(levels)]
            outputs = []
            for head in selected:
                total = 0
                for level, (height, width) in enumerate(self.shapes):
                    level_value = value[
                        :, head * head_dim : (head + 1) * head_dim, :, starts[level] : starts[level] + sizes[level]
                    ].reshape(1, head_dim, height, width)
                    first = (head * levels + level) * points
                    x = grid_x[:, first : first + points].permute(0, 3, 1, 2)  # [1, tokens, points, 1]
                    y = grid_y[:, first : first + points].permute(0, 3, 1, 2)
                    sampled = sample_bilinear(level_value, x, y)  # [1, head_dim, tokens, points]
                    weight = weights[:, level * points : (level + 1) * points, head : head + 1].permute(0, 2, 3, 1)
                    total = total + (sampled * weight).sum(dim=3, keepdim=True)  # [1, head_dim, tokens, 1]
                outputs.append(total)
            concatenated = torch.cat(outputs, 1).reshape(1, len(selected) * head_dim, 1, tokens)
            columns = torch.cat([torch.arange(head * head_dim, (head + 1) * head_dim) for head in selected])
            return F.conv2d(concatenated, self.output.weight[:, columns])

        def first_half(self, h, position):
            """The first half of the heads' share of the attention output projection."""
            return self.attend(h, h + position, range(self.heads // 2))

        def second_half(self, h, partial, position):
            """The second half of the heads, added to the first half's share, then the residual, LayerNorm and
            feed-forward network."""
            attended = partial + self.attend(h, h + position, range(self.heads // 2, self.heads))
            h = channel_layer_norm(h + attended + self.output.bias.view(1, -1, 1, 1), self.norm1)
            return channel_layer_norm(h + self.fc2(F.relu(self.fc1(h))), self.norm2)

    class PixelDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = decoder
            levels = decoder.num_feature_levels
            # The backbone's (channels, size) from low to high resolution, for the levels the decoder attends over.
            low_to_high = [(shape[1], shape[2]) for shape in BACKBONE_SHAPES[::-1][:levels]]
            self.shapes = [(size, size) for _, size in low_to_high]
            with torch.no_grad():
                position = [
                    decoder.position_embedding((1, channels, size, size), "cpu", torch.float32)
                    + decoder.level_embed[level].view(1, -1, 1, 1)
                    for level, (channels, size) in enumerate(low_to_high)
                ]
                position = torch.cat([level.reshape(1, level.shape[1], 1, -1) for level in position], 3)
                valid = torch.ones(1, levels, 2)
                reference = decoder.encoder.get_reference_points(self.shapes, valid, "cpu")[0, :, 0]  # [tokens, 2]
            self.register_buffer("position", position)
            self.layers = torch.nn.ModuleList(
                DeformableLayer(layer, self.shapes, reference) for layer in decoder.encoder.layers
            )

        def embed(self, features1, features2, features3):
            """The input projections: the three scales' tokens [1, HIDDEN, 1, tokens], 1/32 to 1/8."""
            embedded = []
            for level, features in enumerate((features3, features2, features1)):
                conv, norm = self.decoder.input_projections[level]
                embedded.append(group_norm(conv(features), norm))
            return torch.cat([level.reshape(1, level.shape[1], 1, -1) for level in embedded], 3)

        def start(self, features1, features2, features3):
            """The input projections' tokens, and deformable layer 0's first half on them."""
            h = self.embed(features1, features2, features3)
            return h, self.layers[0].first_half(h, self.position)

        def first_half(self, index, h):
            """Deformable layer index's first half of the heads on the tokens."""
            return self.layers[index].first_half(h, self.position)

        def second_half(self, index, h, partial):
            """Deformable layer index's second half of the heads, completing the layer: the next tokens."""
            return self.layers[index].second_half(h, partial, self.position)

        def finish(self, h, features0):
            """The mask features: the FPN level from the 1/8 map and features0, then the mask projection."""
            decoder = self.decoder
            lateral, output = decoder.lateral_convolutions[0], decoder.output_convolutions[0]
            current = group_norm(lateral[0](features0), lateral[1])
            # The 1/8 map is the last of the tokens.
            start = sum(height * width for height, width in self.shapes[:-1])
            height, width = self.shapes[-1]
            finest = h[:, :, :, start : start + height * width].reshape(1, h.shape[1], height, width)
            out = current + F.interpolate(finest, size=current.shape[-2:], mode="bilinear", align_corners=False)
            return decoder.mask_projection(F.relu(group_norm(output[0](out), output[1])))

    return PixelDecoder()


def attention_bias(logits):
    """The masked attention's bias from mask logits [1, keys, 1, queries]: -BIAS on a key whose logit is negative,
    and 0 for a query whose every key is masked."""
    import torch

    masked = torch.clamp(-logits * RAMP, 0, 1)
    any_open = torch.clamp(logits.amax(dim=1, keepdim=True) * RAMP, 0, 1)
    return masked * any_open * -BIAS


def transformer_decoder(module, class_predictor):
    """transformers' Mask2Former transformer module and class predictor with the queries as [1, HIDDEN, 1, QUERIES]
    and the masked attention as a bias."""
    import torch
    import torch.nn.functional as F

    class Attention(torch.nn.Module):
        def __init__(self, q, k, v, o, heads, scaling):
            super().__init__()
            self.q, self.k, self.v, self.o, self.heads = q, k, v, o, heads
            self.q.weight.data *= scaling
            self.q.bias.data *= scaling

        def forward(self, query, key, value, bias=None):
            dim = query.shape[1]
            head_dim = dim // self.heads
            q = self.q(query).reshape(1, head_dim, self.heads, -1)
            k = self.k(key).reshape(1, head_dim, self.heads, -1)
            v = self.v(value).reshape(1, head_dim, self.heads, -1)
            scores = torch.einsum("nchw,nchq->nqhw", q, k)
            if bias is not None:
                scores = scores + bias
            out = torch.einsum("nchw,nqhc->nqhw", scores.softmax(dim=1), v)
            return self.o(out.reshape(1, dim, 1, -1))

    def packed_projection(attention, index, order):
        """Query, key or value (index 0, 1, 2) of nn.MultiheadAttention's packed projection, as a 1x1 convolution."""
        dim = attention.embed_dim
        linear = torch.nn.Linear(dim, dim)
        linear.weight.data = attention.in_proj_weight.detach()[index * dim : (index + 1) * dim].clone()
        linear.bias.data = attention.in_proj_bias.detach()[index * dim : (index + 1) * dim].clone()
        return conv_from_linear(linear, out_order=order)

    def cross_attention(attention):
        dim, heads = attention.embed_dim, attention.num_heads
        order = head_major_to_dim_major(dim, heads)
        projections = [packed_projection(attention, index, order) for index in range(3)]
        output = conv_from_linear(attention.out_proj, in_order=order)
        return Attention(*projections, output, heads, (dim // heads) ** -0.5)

    def self_attention(attention):
        dim, heads = attention.embed_dim, attention.num_heads
        order = head_major_to_dim_major(dim, heads)
        return Attention(
            conv_from_linear(attention.q_proj, out_order=order),
            conv_from_linear(attention.k_proj, out_order=order),
            conv_from_linear(attention.v_proj, out_order=order),
            conv_from_linear(attention.out_proj, in_order=order),
            heads,
            attention.scaling,
        )

    def as_queries(embedding):
        """An embedding table [queries, dim] as [1, dim, 1, queries]."""
        return embedding.weight.detach().T.reshape(1, -1, 1, embedding.num_embeddings).clone()

    class TransformerDecoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            decoder = module.decoder
            self.levels = module.num_feature_levels
            if any(list(projection.parameters()) for projection in module.input_projections):
                raise ValueError(
                    "Unsupported Mask2Former checkpoint: the transformer decoder's input projections must be "
                    "identities (enforce_input_projection: false)"
                )
            dim = module.queries_embedder.embedding_dim
            with torch.no_grad():
                positions = [
                    module.position_embedder((1, dim, size, size), "cpu", torch.float32).reshape(1, dim, 1, -1)
                    for size in SCALE_SIZES
                ]
            self.register_buffer("positions", torch.cat(positions, 3))
            self.register_buffer("level_embed", module.level_embed.weight.detach().clone())
            self.register_buffer("query_position", as_queries(module.queries_embedder))
            self.register_buffer("query_features", as_queries(module.queries_features))
            self.norm = decoder.layernorm
            self.mask_embedder = torch.nn.ModuleList(
                conv_from_linear(block.layers[0]) for block in decoder.mask_predictor.mask_embedder.layers
            )
            self.cross = torch.nn.ModuleList(cross_attention(layer.cross_attn) for layer in decoder.layers)
            self.self_attn = torch.nn.ModuleList(self_attention(layer.self_attn) for layer in decoder.layers)
            self.cross_norms = torch.nn.ModuleList(layer.cross_attn_layer_norm for layer in decoder.layers)
            self.self_norms = torch.nn.ModuleList(layer.self_attn_layer_norm for layer in decoder.layers)
            self.final_norms = torch.nn.ModuleList(layer.final_layer_norm for layer in decoder.layers)
            self.fc1 = torch.nn.ModuleList(conv_from_linear(layer.fc1) for layer in decoder.layers)
            self.fc2 = torch.nn.ModuleList(conv_from_linear(layer.fc2) for layer in decoder.layers)
            self.classifier = conv_from_linear(class_predictor)

        def mask_embedding(self, normed):
            """The mask predictor's MLP: ReLU between its layers, none after the last."""
            *hidden, last = self.mask_embedder
            for layer in hidden:
                normed = F.relu(layer(normed))
            return last(normed)

        def forward(self, mask_features, tokens):
            """tokens: the three multi-scale feature maps as one [1, HIDDEN, 1, tokens] sequence, 1/32 to 1/8, as
            the pixel decoder's deformable layers leave them."""
            dim = mask_features.shape[1]
            scales, keys, resized = [], [], []
            start = 0
            for level, size in enumerate(SCALE_SIZES):
                count = size * size
                features = tokens[:, :, :, start : start + count] + self.level_embed[level].view(1, -1, 1, 1)
                scales.append(features)
                keys.append(features + self.positions[:, :, :, start : start + count])
                small = F.interpolate(mask_features, size=(size, size), mode="bilinear", align_corners=False)
                resized.append(small.reshape(1, dim, 1, count))
                start += count
            h = self.query_features
            normed = channel_layer_norm(h, self.norm)
            embedding = self.mask_embedding(normed)
            for index in range(len(self.cross)):
                level = index % self.levels
                bias = attention_bias(torch.einsum("nchw,nchq->nqhw", embedding, resized[level]))
                attended = self.cross[index](h + self.query_position, keys[level], scales[level], bias)
                h = channel_layer_norm(h + attended, self.cross_norms[index])
                q = h + self.query_position
                h = channel_layer_norm(h + self.self_attn[index](q, q, h), self.self_norms[index])
                h = channel_layer_norm(h + self.fc2[index](F.relu(self.fc1[index](h))), self.final_norms[index])
                normed = channel_layer_norm(h, self.norm)
                embedding = self.mask_embedding(normed)
            height, width = mask_features.shape[-2:]
            masks = torch.einsum("nchw,nchq->nqhw", mask_features.reshape(1, dim, 1, height * width), embedding)
            return self.classifier(normed), masks.reshape(1, -1, height, width)

    return TransformerDecoder()


def build_components(model):
    """Each component's module by name, in COMPONENTS order, from transformers' Mask2Former."""
    import torch

    class Component(torch.nn.Module):
        """One component: the part of a rebuilt module that compiles as its own graph."""

        def __init__(self, module, part):
            super().__init__()
            self.module, self.part = module, part

        def forward(self, *inputs):
            return self.part(*inputs)

    pixel_level = model.model.pixel_level_module
    backbone = swin_backbone(pixel_level.encoder)
    decoder = pixel_decoder(pixel_level.decoder)
    parts = {"backbone_0": (backbone, backbone.start), "backbone_1": (backbone, backbone.finish)}
    for layer in range(len(decoder.layers)):
        first_half = functools.partial(decoder.first_half, layer) if layer else decoder.start
        parts[f"pixel_decoder_{2 * layer}"] = (decoder, first_half)
        parts[f"pixel_decoder_{2 * layer + 1}"] = (decoder, functools.partial(decoder.second_half, layer))
    parts[f"pixel_decoder_{2 * len(decoder.layers)}"] = (decoder, decoder.finish)
    head = transformer_decoder(model.model.transformer_module, model.class_predictor)
    parts["transformer_decoder"] = (head, head.forward)
    if list(parts) != COMPONENTS:
        raise ValueError(f"the checkpoint builds the components {list(parts)}, INTERFACES declares {COMPONENTS}")
    return {component: Component(module, part).eval() for component, (module, part) in parts.items()}


def export_graph(module, component, output):
    import onnxsim
    import torch

    interface = INTERFACES[component]
    with torch.inference_mode():
        torch.onnx.export(
            module,
            tuple(torch.zeros(shape) for shape in interface["inputs"].values()),
            str(output),
            input_names=list(interface["inputs"]),
            output_names=list(interface["outputs"]),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    # Constant folding only: with onnxsim's graph optimizations off, the graph keeps the operators the rewrite chose.
    simplified, valid = onnxsim.simplify(onnx.load(output), perform_optimization=False)
    if not valid:
        raise RuntimeError(f"onnxsim could not validate the folded {component}")
    onnx.save(simplified, output)


def validate_export(path, component):
    """Fail unless the graph is a self-contained float32 ONNX at the registry's opset with the component's declared
    inputs and outputs, in order."""
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model, full_check=True)
    require_onnx_opset_version(model)
    interface = INTERFACES[component]
    for kind, values in (("inputs", model.graph.input), ("outputs", model.graph.output)):
        shapes = [(value.name, [dim.dim_value for dim in value.type.tensor_type.shape.dim]) for value in values]
        if shapes != list(interface[kind].items()):
            raise ValueError(f"{component} has {kind} {shapes}, expected {list(interface[kind].items())}")
        if any(value.type.tensor_type.elem_type != onnx.TensorProto.FLOAT for value in values):
            raise ValueError(f"every {component} tensor in {kind} must be float32")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError(f"{component} must hold every tensor itself, without external data")


def prepare_model(source, output_dir):
    """Write each component's FP32 graph as <output_dir>/<component>.onnx.

    source is the pinned checkpoint's config.json, with its weights beside it. Returns the path of each graph, in
    COMPONENTS order."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for component, module in build_components(load_checkpoint(source)).items():
        paths[component] = output_dir / f"{component}.onnx"
        export_graph(module, component, paths[component])
        validate_export(paths[component], component)
    return paths
