"""RT-DETRv2 R50vd-m's backbone and decoder as PyTorch modules that the compiler keeps on the MLA, for surgery.py."""

from copy import deepcopy
from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional
from torch.nn.utils.fusion import fuse_conv_bn_weights

# The epsilon of the reference implementation's frozen batch normalization, which stores none.
FROZEN_BATCH_NORM_EPSILON = 1e-5


class Backbone(nn.Module):
    """From an image to the decoder's feature maps, and one class score and box offset per map cell."""

    def __init__(self, detector, map_sides):
        super().__init__()
        model = deepcopy(detector.model)
        fuse_batch_norms(model)
        merge_repvgg_branches(model.encoder)
        (intra_scale,) = model.encoder.aifi
        model.encoder.aifi = nn.ModuleList([IntraScaleLayer(intra_scale, map_sides[-1])])

        self.resnet = model.backbone.model
        self.encoder_input_proj = model.encoder_input_proj
        self.encoder = model.encoder
        self.decoder_input_proj = model.decoder_input_proj
        self.enc_output = model.enc_output
        self.enc_score_head = model.enc_score_head
        self.enc_bbox_head = model.enc_bbox_head

        # The reference implementation zeroes the features of cells whose anchor touches the image border, so each of
        # them gets the score of a zero feature. Masking the scores is far less work than masking the features. The
        # CPU ignores the offsets of those cells.
        _, inside = detector.model.generate_anchors(tuple((side, side) for side in map_sides))
        score, _ = self.propose(torch.zeros(1, 1, self.enc_score_head.in_features))
        self.map_sides = map_sides
        self.register_buffer("inside", inside[..., 0].float())
        self.register_buffer("border_scores", (1 - self.inside) * score)

    def forward(self, image):
        stages = self.resnet(image).feature_maps
        stages = [project(stage) for project, stage in zip(self.encoder_input_proj, stages, strict=True)]
        encoded = self.encoder(stages).last_hidden_state
        maps = [project(feature_map) for project, feature_map in zip(self.decoder_input_proj, encoded, strict=True)]

        proposals = [
            self.propose(feature_map.reshape(1, -1, side * side).transpose(1, 2))
            for feature_map, side in zip(maps, self.map_sides, strict=True)
        ]
        scores, offsets = (torch.cat(parts, dim=1) for parts in zip(*proposals, strict=True))

        return *maps, scores * self.inside + self.border_scores, offsets

    def propose(self, features):
        features = self.enc_output(features)
        return self.enc_score_head(features).amax(-1), self.enc_bbox_head(features)


class Decoder(nn.Module):
    """From the feature maps and the selected proposals to each query's box logits before the last two offsets, the sum
    of those offsets, and class logits."""

    def __init__(self, detector, map_sides, reference_bound):
        super().__init__()
        model = deepcopy(detector.model)
        decoder = model.decoder
        self.reference_bound = reference_bound
        self.enc_output = model.enc_output
        self.boxes = BoxTable()
        self.query_pos_head = decoder.query_pos_head
        first = self.query_pos_head.layers[0]
        # The first layer reads the center in [0, 1]. BoxTable gives it in [-1, 1].
        center, size = first.weight[:, :2] / 2, first.weight[:, 2:]
        self.query_pos_head.layers[0] = linear(torch.cat([center, size], dim=1), first.bias + center.sum(1))
        self.layers = decoder.layers
        for layer in self.layers:
            layer.self_attn = SelfAttention(layer.self_attn)
            layer.encoder_attn = DeformableAttention(layer.encoder_attn, map_sides)
        self.bbox_embed = decoder.bbox_embed
        # Only the last layer's classes are read.
        self.class_embed = decoder.class_embed[-1]

    def forward(self, *inputs):
        *maps, selected, references = inputs
        # The backbone computes these rows for its scores too, but sending all 8,400 of them costs more than 300 again.
        hidden = self.enc_output(selected)

        steps = []
        for layer, bbox_embed in zip(self.layers, self.bbox_embed, strict=True):
            # The reference implementation passes sigmoid(z) between layers and inverts it with a clamped logit.
            # Clamping z gives the same reference without Log, a lookup table too coarse for it in BF16.
            references = references.clamp(-self.reference_bound, self.reference_bound)
            boxes = self.boxes(references)
            position = self.query_pos_head(boxes)

            hidden = layer.self_attn_layer_norm(hidden + layer.self_attn(hidden, position))
            hidden = layer.encoder_attn_layer_norm(hidden + layer.encoder_attn(hidden + position, boxes, maps))
            hidden = layer.final_layer_norm(hidden + layer.mlp(hidden))

            offsets = bbox_embed(hidden)
            steps.append((references, offsets))
            references = references + offsets

        # The CPU adds the last two offsets in float32, where a box keeps the precision BF16 would round away. The last
        # offset alone is not enough, because it is constant in RT-DETRv2-L and RT-DETRv2-X.
        (previous, offsets), (_, last_offsets) = steps[-2:]
        return previous, offsets + last_offsets, self.class_embed(hidden)


class BoxTable(nn.Module):
    """A box from its logits z, with the center 2 * sigmoid(z) - 1 in GridSample's range and the size sigmoid(z).

    On the MLA, a BF16 Sigmoid moves a center by up to 3.3 of 640 pixels, and this table of straight segments by up to
    0.8. The MLA adds the products of a linear layer in float32, so only the result is rounded.
    """

    # The widths of the segments from z = 0 outwards, narrow where the curve bends. Each segment starts at a multiple
    # of its width that BF16 holds exactly.
    WIDTHS = (1 / 4, *[1 / 8] * 30, *[1 / 4] * 6, *[1 / 2] * 3, 1, 2, 2)

    def __init__(self):
        super().__init__()
        widths = torch.tensor(self.WIDTHS, dtype=torch.float64)
        ends = widths.cumsum(0)

        # Each height makes up for the rounding of the ones before it, so BF16 rounding does not add up.
        heights = []
        for end in ends:
            heights.append((torch.tanh(end / 2) - sum(heights)).to(torch.bfloat16).double())
        heights = torch.stack(heights)

        # A segment gives the share of its width that z covers. The table is odd, so it holds each segment twice.
        slopes = torch.cat([1 / widths, -1 / widths])
        starts = ((ends - widths) / widths).repeat(2)
        table = torch.cat([heights, -heights])
        coordinates = torch.eye(4, dtype=torch.float64)
        scale = torch.tensor([1.0, 1.0, 0.5, 0.5], dtype=torch.float64)
        self.segments = linear(torch.kron(coordinates, slopes[:, None]).float(), -starts.repeat(4).float())
        self.heights = linear(torch.kron(coordinates * scale, table[None]).float(), torch.tensor([0.0, 0.0, 0.5, 0.5]))

    def forward(self, logits):
        return self.heights(self.segments(logits).clamp(0, 1))


class IntraScaleLayer(nn.Module):
    """The encoder's transformer layer on the stride-32 map, with its position embedding as a constant."""

    def __init__(self, intra_scale, side):
        super().__init__()
        (layer,) = intra_scale.layers
        self.side = side
        self.self_attn = SelfAttention(layer.self_attn)
        self.self_attn_layer_norm = layer.self_attn_layer_norm
        self.mlp = layer.mlp
        self.final_layer_norm = layer.final_layer_norm
        position = intra_scale.position_embedding(side, side, torch.device("cpu"), torch.float32)
        self.register_buffer("position", position.detach().clone())

    def forward(self, feature_map):
        channels, tokens = self.position.shape[2], self.position.shape[1]
        hidden = feature_map.reshape(1, channels, tokens).transpose(1, 2)
        hidden = self.self_attn_layer_norm(hidden + self.self_attn(hidden, self.position))
        hidden = self.final_layer_norm(hidden + self.mlp(hidden))
        return hidden.transpose(1, 2).reshape(1, channels, self.side, self.side)


class SelfAttention(nn.Module):
    """Multi-head attention whose query and key add a position embedding, with the score scale in the query weights."""

    def __init__(self, attention):
        super().__init__()
        self.head_width = attention.head_dim
        self.query = scaled_linear(attention.q_proj, attention.scaling)
        self.key, self.value, self.output = attention.k_proj, attention.v_proj, attention.o_proj

    def forward(self, hidden, position):
        query, key = self.split_heads(self.query(hidden + position)), self.split_heads(self.key(hidden + position))
        value = self.split_heads(self.value(hidden))
        # Einsum, because a MatMul between queries keeps the compiler from sampling all heads in one GridSample.
        weights = torch.einsum("bhqc,bhkc->bhqk", query, key).softmax(-1)
        context = torch.einsum("bhqk,bhkc->bhqc", weights, value)
        return self.output(context.transpose(1, 2).reshape(hidden.shape))

    def split_heads(self, tokens):
        _, count, width = tokens.shape
        return tokens.reshape(1, count, width // self.head_width, self.head_width).transpose(1, 2)


class DeformableAttention(nn.Module):
    """Sample every feature map at each query's points and sum the samples with the query's weights.

    The heads are the batch of one GridSample per map, and one linear layer produces the points of all maps.
    """

    def __init__(self, attention, map_sides):
        super().__init__()
        if attention.method != "default" or len(set(attention.n_points_list)) != 1:
            raise ValueError("expected bilinear sampling with the same number of points on each map")
        self.heads = attention.n_heads
        self.points = attention.n_points_list[0]
        self.map_sides = map_sides
        self.value = pointwise_conv(attention.value_proj)
        self.weights = attention.attention_weights
        self.output = attention.output_proj

        # A point is center + offset * size * offset_scale / points in [0, 1], and GridSample reads [-1, 1]. The offsets
        # move from [head, point, xy] to [point, head, xy] order, so that each map's points are one slice.
        total = self.points * len(map_sides)
        order = torch.arange(self.heads * total * 2).reshape(self.heads, total, 2).transpose(0, 1).flatten()
        self.offsets = scaled_linear(attention.sampling_offsets, 2 * attention.offset_scale / self.points, order)
        # Fixed layers that repeat a box's center and its size for every point.
        center, size = torch.eye(4)[[0, 1]], torch.eye(4)[[2, 3]]
        self.center = linear(center.repeat(self.heads * total, 1))
        self.size = linear(size.repeat(self.heads * total, 1))

    def forward(self, queries, boxes, maps):
        count = queries.shape[1]
        total = self.points * len(self.map_sides)
        grids = self.offsets(queries) * self.size(boxes) + self.center(boxes)
        grids = grids.reshape(1, count, total, self.heads * 2).permute(0, 3, 1, 2)
        weights = self.weights(queries).reshape(1, count, self.heads, total).softmax(-1).transpose(1, 2)

        samples = []
        for level, (feature_map, side) in enumerate(zip(maps, self.map_sides, strict=True)):
            points = slice(level * self.points, (level + 1) * self.points)
            samples.append(
                functional.grid_sample(
                    self.value(feature_map).reshape(self.heads, -1, side, side),
                    grids[..., points].reshape(self.heads, 2, count, self.points).permute(0, 2, 3, 1),
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                )
            )
        context = (torch.cat(samples, dim=-1) * weights.reshape(self.heads, 1, count, total)).sum(-1)

        return self.output(context.reshape(1, -1, count).transpose(1, 2))


def fuse_batch_norms(module):
    """Fold each batch normalization into the convolution registered before it."""
    for (_, layer), (name, following) in pairwise(list(module.named_children())):
        if isinstance(layer, nn.Conv2d) and hasattr(following, "running_var"):
            layer.weight, layer.bias = fuse_conv_bn_weights(
                layer.weight,
                layer.bias,
                following.running_mean,
                following.running_var,
                getattr(following, "eps", FROZEN_BATCH_NORM_EPSILON),
                following.weight,
                following.bias,
            )
            setattr(module, name, nn.Identity())

    for child in module.children():
        fuse_batch_norms(child)


def merge_repvgg_branches(encoder):
    """Add each RepVGG block's 1x1 kernel to the center of its 3x3 kernel, so one convolution computes both."""
    for stage in (*encoder.fpn_blocks, *encoder.pan_blocks):
        for index, block in enumerate(stage.bottlenecks):
            merged, pointwise = block.conv1.conv, block.conv2.conv
            merged.weight = parameter(merged.weight + functional.pad(pointwise.weight, (1, 1, 1, 1)))
            merged.bias = parameter(merged.bias + pointwise.bias)
            stage.bottlenecks[index] = nn.Sequential(merged, block.activation)


def scaled_linear(layer, scale, order=slice(None)):
    return linear(layer.weight[order] * scale, layer.bias[order] * scale)


def linear(weight, bias=None):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
    layer.weight = parameter(weight)
    if bias is not None:
        layer.bias = parameter(bias)
    return layer


def pointwise_conv(layer):
    """The linear layer as a 1x1 convolution, which reads a feature map without flattening it to tokens."""
    conv = nn.Conv2d(layer.in_features, layer.out_features, 1)
    conv.weight, conv.bias = parameter(layer.weight[:, :, None, None]), parameter(layer.bias)
    return conv


def parameter(value):
    return nn.Parameter(value.detach().clone(), requires_grad=False)
