"""EfficientSAM3's image model: image encoder, prompt fusion, box decoder, scores and masks for one prompt."""

from __future__ import annotations

import math

import torch
from image_encoder import ImageEncoder
from layers import MASKED, NORM_EPS, Attention, Linear, Mlp, Norm, constant, count, linear, plain_conv
from surgery import CONTEXT, FEATURES, GRID, IMAGE_SIZE, QUERIES, log, position_encoding, reciprocal_sqrt, sin_cos
from torch import nn
from torch.nn import functional as F

HEADS = 8
GROUPS = 8
SCORE_SCALE, SCORE_LIMIT = 0.0625, 12.0
# Upstream limits a box coordinate to [0.001, 0.999] before each refinement, which is this limit on its logit.
LOGIT_LIMIT = math.log(0.999 / 0.001)
# Columns turn a center-size box (cx, cy, w, h) into its corners (x1, y1, x2, y2).
CORNERS = torch.tensor([[1.0, 0, 1, 0], [0, 1, 0, 1], [-0.5, 0, 0.5, 0], [0, -0.5, 0, 0.5]])


class ImageModel(nn.Module):
    def __init__(self, state, grid=GRID):
        super().__init__()
        self.grid = grid
        self.image_encoder = ImageEncoder(state, grid)
        self.position = constant(position_encoding(grid).permute(0, 2, 3, 1).reshape(1, 1, grid**2, FEATURES))
        self.geometry = GeometryEncoder(state, "geometry_encoder")
        layers = "transformer.encoder.layers."
        self.fusion = nn.ModuleList(FusionLayer(state, f"{layers}{index}") for index in range(count(state, layers)))
        self.decoder = Decoder(state, "transformer.decoder", grid)
        self.scoring = Scoring(state, "dot_prod_scoring")
        self.masks = MaskHead(state, "segmentation_head", grid)
        self.corners, self.one = constant(CORNERS * IMAGE_SIZE), constant(torch.ones(1, 1, 1, 1))

    def forward(self, pixel_values, text):
        scale4, scale2, scale1 = self.image_encoder(pixel_values)
        memory = scale1.permute(0, 2, 3, 1).reshape(1, 1, self.grid**2, FEATURES)
        geometry = self.geometry(memory, self.position)

        # The geometry token is always valid, and padding rows of the text never are.
        prompt = torch.cat([text[:, :CONTEXT].reshape(1, 1, CONTEXT, FEATURES), geometry], 2)
        valid = torch.cat([text[:, CONTEXT:, :CONTEXT].reshape(1, 1, 1, CONTEXT), self.one], -1)
        prompt_bias = (valid - 1) * -MASKED

        fused = memory
        for layer in self.fusion:
            fused = layer(fused, self.position, prompt, prompt_bias)

        queries, boxes, presence = self.decoder(fused, self.position, prompt, prompt_bias)
        scores = torch.sigmoid(self.scoring(queries, prompt, prompt_bias)) * torch.sigmoid(presence)
        detections = torch.cat([torch.matmul(boxes, self.corners), scores, torch.zeros_like(scores)], -1)
        masks = self.masks(fused, prompt, prompt_bias, (scale2, scale4), queries)

        return detections.reshape(1, QUERIES, 6), masks


class GeometryEncoder(nn.Module):
    """Upstream's encoder of box and point prompts. Without one it turns a constant token into an image summary."""

    def __init__(self, state, name):
        super().__init__()
        token = linear(state, f"{name}.final_proj")(state[f"{name}.cls_embed.weight"])
        self.token = constant(Norm(state, f"{name}.norm")(token).reshape(1, 1, 1, FEATURES))
        layers = f"{name}.encode."
        self.layers = nn.ModuleList(GeometryLayer(state, f"{layers}{index}") for index in range(count(state, layers)))
        self.norm = Norm(state, f"{name}.encode_norm")

    def forward(self, memory, position):
        x, key = self.token, memory + position
        for layer in self.layers:
            x = layer(x, key, memory)

        return self.norm(x)


class GeometryLayer(nn.Module):
    def __init__(self, state, name):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = (Norm(state, f"{name}.norm{index}") for index in (1, 2, 3))
        # Self-attention over a single token returns its value projection exactly.
        weight, bias = state[f"{name}.self_attn.in_proj_weight"], state[f"{name}.self_attn.in_proj_bias"]
        self.value = Linear(weight[2 * FEATURES :], bias[2 * FEATURES :])
        self.output = linear(state, f"{name}.self_attn.out_proj")
        self.cross_attention = Attention(state, f"{name}.cross_attn_image", HEADS)
        self.linear1, self.linear2 = linear(state, f"{name}.linear1"), linear(state, f"{name}.linear2")

    def forward(self, x, key, memory):
        x = x + self.output(self.value(self.norm1(x)))
        x = x + self.cross_attention(self.norm2(x), key, memory)

        return x + self.linear2(F.relu(self.linear1(self.norm3(x))))


class FusionLayer(nn.Module):
    """Mix the image tokens with each other and with the prompt."""

    def __init__(self, state, name):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = (Norm(state, f"{name}.norm{index}") for index in (1, 2, 3))
        self.self_attention = Attention(state, f"{name}.self_attn", HEADS)
        self.cross_attention = Attention(state, f"{name}.cross_attn_image", HEADS)
        self.linear1, self.linear2 = linear(state, f"{name}.linear1"), linear(state, f"{name}.linear2")

    def forward(self, x, position, prompt, prompt_bias):
        h = self.norm1(x)
        x = x + self.self_attention(h + position, h + position, h)
        x = x + self.cross_attention(self.norm2(x), prompt, prompt, prompt_bias)

        return x + self.linear2(F.relu(self.linear1(self.norm3(x))))


class Decoder(nn.Module):
    """Refine 200 boxes over the decoder layers, and predict whether the prompt is present at all."""

    def __init__(self, state, name, grid):
        super().__init__()
        self.grid = grid
        layers = f"{name}.layers."
        self.layers = nn.ModuleList(DecoderLayer(state, f"{layers}{index}") for index in range(count(state, layers)))
        self.norm, self.box_head = Norm(state, f"{name}.norm"), Mlp(state, f"{name}.bbox_embed")
        self.bias_x, self.bias_y = Mlp(state, f"{name}.boxRPB_embed_x"), Mlp(state, f"{name}.boxRPB_embed_y")
        self.presence_norm = Norm(state, f"{name}.presence_token_out_norm")
        self.presence_head = Mlp(state, f"{name}.presence_token_head")

        self.query = constant(state[f"{name}.query_embed.weight"].reshape(1, 1, QUERIES, FEATURES))
        self.presence = constant(state[f"{name}.presence_token.weight"].reshape(1, 1, 1, FEATURES))
        self.presence_position = constant(torch.zeros(1, 1, 1, FEATURES))
        self.presence_bias = constant(torch.zeros(1, HEADS, 1, grid**2))
        self.box_logits = constant(state[f"{name}.reference_points.weight"].reshape(1, 1, QUERIES, 4))
        self._set_box_embedding(state, name)
        self._set_box_offsets(grid)

    def _set_box_embedding(self, state, name):
        """Prepare the sine embedding of a box: 64 angles for each of y, x, width and height.

        Upstream interleaves sines and cosines. Here all sines come first, so the columns of the first layer that
        reads them are permuted to match.
        """
        steps = torch.arange(0, 128, 2, dtype=torch.float32)
        frequency = 2 * math.pi / 10000 ** (steps / 128)
        angles = torch.zeros(4, 256)
        for block, coordinate in enumerate((1, 0, 2, 3)):
            angles[coordinate, block * 64 : (block + 1) * 64] = frequency
        self.angles = constant(angles)

        self.reference_head = Mlp(state, f"{name}.ref_point_head")
        first = self.reference_head.layers[0]
        first.weight = constant(torch.cat([first.weight[:, 0::2], first.weight[:, 1::2]], 1))

    def _set_box_offsets(self, grid):
        """Prepare 8 * (grid line - box edge) for every pair as one affine map of the box, exact in float32."""
        lines = (8 * torch.arange(grid, dtype=torch.float32) / grid).repeat_interleave(2)
        self.lines = constant(lines)
        self.x_edges = constant((-8 * CORNERS[:, 0::2]).repeat(1, grid))
        self.y_edges = constant((-8 * CORNERS[:, 1::2]).repeat(1, grid))
        # Copy a row's bias to each of its tokens, and a column's bias to each of its tokens.
        identity, ones = torch.eye(grid), torch.ones(1, grid)
        self.expand_y = constant(torch.kron(identity, ones))
        self.expand_x = constant(torch.kron(ones, identity))

    def forward(self, memory, position, prompt, prompt_bias):
        key, target, presence, box_logits = memory + position, self.query, self.presence, self.box_logits
        for layer in self.layers:
            reference = torch.sigmoid(box_logits)
            sines, cosines = sin_cos(torch.matmul(reference, self.angles))
            query_position = self.reference_head(torch.cat([sines, cosines], -1))
            x = layer(
                torch.cat([presence, target], 2),
                torch.cat([self.presence_position, query_position], 2),
                prompt,
                prompt_bias,
                key,
                memory,
                self.box_bias(reference),
            )
            presence, target = x[:, :, :1], x[:, :, 1:]
            queries = self.norm(target)
            box_logits = refine(box_logits, self.box_head(queries))

        return queries, torch.sigmoid(box_logits), self.presence_head(self.presence_norm(presence))

    def box_bias(self, reference):
        """Return each query's attention bias from the signed log distance of its box edges to the grid lines."""
        shape = (1, QUERIES, self.grid, 2)
        offsets_y = (torch.matmul(reference, self.y_edges) + self.lines).reshape(shape)
        offsets_x = (torch.matmul(reference, self.x_edges) + self.lines).reshape(shape)
        bias_y = self.bias_y(signed_log(offsets_y)).permute(0, 3, 1, 2)
        bias_x = self.bias_x(signed_log(offsets_x)).permute(0, 3, 1, 2)
        bias = torch.matmul(bias_y, self.expand_y) + torch.matmul(bias_x, self.expand_x)

        return torch.cat([self.presence_bias, bias], 2)


class DecoderLayer(nn.Module):
    def __init__(self, state, name):
        super().__init__()
        self.self_attention, self.norm2 = Attention(state, f"{name}.self_attn", HEADS), Norm(state, f"{name}.norm2")
        self.text_attention = Attention(state, f"{name}.ca_text", HEADS)
        self.text_norm = Norm(state, f"{name}.catext_norm")
        self.image_attention, self.norm1 = Attention(state, f"{name}.cross_attn", HEADS), Norm(state, f"{name}.norm1")
        self.linear1, self.linear2 = linear(state, f"{name}.linear1"), linear(state, f"{name}.linear2")
        self.norm3 = Norm(state, f"{name}.norm3")

    def forward(self, x, position, prompt, prompt_bias, key, memory, box_bias):
        x = self.norm2(x + self.self_attention(x + position, x + position, x))
        x = self.text_norm(x + self.text_attention(x + position, prompt, prompt, prompt_bias))
        x = self.norm1(x + self.image_attention(x + position, key, memory, box_bias))

        return self.norm3(x + self.linear2(F.relu(self.linear1(x))))


def signed_log(offsets):
    """Return sign(t) * log2(|t| + 1) / 3 without Sign or Abs. The offsets stay within 12 grid units of a box edge."""
    return (log(1 + F.relu(offsets)) - log(1 + F.relu(-offsets))) * (1 / (3 * math.log(2)))


def refine(box_logits, delta):
    """Return the logits of upstream's sigmoid(delta + inverse_sigmoid(sigmoid(box_logits))).

    Upstream passes boxes between layers and recovers their logits with Log and Div. Passing the logits needs neither.
    Beyond the limit upstream's clamped logit differs from this one by at most 0.00101.
    """
    return box_logits.clamp(-LOGIT_LIMIT, LOGIT_LIMIT) + delta


def mean_of_valid(tokens, bias):
    """Average the tokens [1, 1, K, C] whose attention bias [1, 1, 1, K] is zero, without a division.

    Equal biases share the softmax equally, and MASKED leaves a padding token exactly zero.
    """
    weights = bias.permute(0, 3, 1, 2).softmax(1).permute(0, 2, 3, 1)

    return torch.einsum("bnqk,bnkc->bnqc", weights, tokens)


class Scoring(nn.Module):
    """Score each query against the mean of the prompt's features."""

    def __init__(self, state, name):
        super().__init__()
        self.mlp, self.norm = Mlp(state, f"{name}.prompt_mlp"), Norm(state, f"{name}.prompt_mlp.out_norm")
        prompt = linear(state, f"{name}.prompt_proj")
        # The logit scale is a power of two, so folding it into the projection is exact.
        self.prompt = Linear(prompt.weight * SCORE_SCALE, prompt.bias * SCORE_SCALE)
        self.query = linear(state, f"{name}.hs_proj")

    def forward(self, queries, prompt, prompt_bias):
        prompt = self.norm(prompt + self.mlp(prompt))
        pooled = self.prompt(mean_of_valid(prompt, prompt_bias))
        logits = torch.einsum("bnqc,bnkc->bnqk", self.query(queries), pooled)

        return logits.clamp(-SCORE_LIMIT, SCORE_LIMIT)


class MaskHead(nn.Module):
    def __init__(self, state, name, grid):
        super().__init__()
        self.grid = grid
        decoder = f"{name}.pixel_decoder"
        self.norm = Norm(state, f"{name}.cross_attn_norm")
        self.attention = Attention(state, f"{name}.cross_attend_prompt", HEADS)
        self.convs = nn.ModuleList(plain_conv(state, f"{decoder}.conv_layers.{index}") for index in range(2))
        self.group_norms = nn.ModuleList(GroupNorm(state, f"{decoder}.norms.{index}") for index in range(2))
        self.queries = Mlp(state, f"{name}.mask_predictor.mask_embed")
        self._fold_instance_head(state, f"{name}.instance_seg_head")

    def _fold_instance_head(self, state, name):
        """Move the instance head's 1x1 conv from every mask pixel to the 200 queries.

        (W p + b) . q = p . (W^T q) + b . q, so the queries' last layer returns W^T q and b . q as one more column.
        """
        last = self.queries.layers[-1]
        weight, bias = state[f"{name}.weight"][:, :, 0, 0], state[f"{name}.bias"]
        fold = torch.cat([weight.t(), bias[None]])
        self.queries.layers[-1] = Linear(fold @ last.weight, fold @ last.bias)

    def forward(self, memory, prompt, prompt_bias, features, queries):
        x = memory + self.attention(self.norm(memory), prompt, prompt, prompt_bias)
        x = x.reshape(1, self.grid, self.grid, FEATURES).permute(0, 3, 1, 2)
        for conv, norm, feature in zip(self.convs, self.group_norms, features, strict=True):
            x = feature + F.interpolate(x, size=feature.shape[-2:], mode="nearest")
            x = F.relu(norm(conv(x)))

        weights = self.queries(queries)
        masks = torch.einsum("ndhw,ndhq->nqhw", x, weights[..., :FEATURES].permute(0, 3, 1, 2))

        return masks + weights[..., FEATURES:].reshape(1, QUERIES, 1, 1)


class GroupNorm(nn.Module):
    """GroupNorm with 1x1 convs that average each group's channels and copy the result back.

    No tensor is split or reshaped per group, and the reciprocal square root stays in BF16.
    """

    def __init__(self, state, name):
        super().__init__()
        channels = state[f"{name}.weight"].shape[0]
        size = channels // GROUPS
        members = torch.kron(torch.eye(GROUPS), torch.ones(1, size))
        self.average = constant((members / size)[:, :, None, None])
        self.expand = constant(members.t()[:, :, None, None])
        self.weight = constant(state[f"{name}.weight"].reshape(1, -1, 1, 1))
        self.bias = constant(state[f"{name}.bias"].reshape(1, -1, 1, 1))

    def forward(self, x):
        centered = x - F.conv2d(self.group_mean(x), self.expand)
        scale = reciprocal_sqrt(self.group_mean(centered * centered) + NORM_EPS)

        return centered * (F.conv2d(scale, self.expand) * self.weight) + self.bias

    def group_mean(self, x):
        return F.adaptive_avg_pool2d(F.conv2d(x, self.average), 1)
