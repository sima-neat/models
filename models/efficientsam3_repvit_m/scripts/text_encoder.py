"""SAM 3's text encoder: a causal CLIP-style transformer that returns one feature row per token."""

from __future__ import annotations

import torch
from layers import MASKED, Norm, SelfAttention, constant, count, gelu, linear
from surgery import CONTEXT, FEATURES, VOCABULARY
from torch import nn

PREFIX = "backbone.language_backbone"
HEADS = 16
# The MLA cannot gather rows from the 49,408-row token table, so the lookup is a product of one-hot rows with the table,
# in this many vocabulary chunks.
VOCABULARY_CHUNKS = 16


class TextEncoder(nn.Module):
    def __init__(self, state):
        super().__init__()
        encoder = f"{PREFIX}.encoder"
        self.chunk = VOCABULARY // VOCABULARY_CHUNKS
        table = state[f"{encoder}.token_embedding.weight"]
        self.table = nn.ParameterList(constant(part) for part in table.split(self.chunk))
        self.position = constant(state[f"{encoder}.positional_embedding"][:CONTEXT])
        blocks = f"{encoder}.transformer.resblocks."
        self.blocks = nn.ModuleList(Block(state, f"{blocks}{index}") for index in range(count(state, blocks)))
        self.norm, self.resizer = Norm(state, f"{encoder}.ln_final"), linear(state, f"{PREFIX}.resizer")
        self.register_buffer("causal", torch.full((1, 1, CONTEXT, CONTEXT), MASKED).triu(1))

    def forward(self, token_one_hot):
        rows = token_one_hot.reshape(1, 1, CONTEXT, VOCABULARY)
        # A one-hot row selects from one chunk and gets exact zeros from the others.
        x = self.position
        for index, part in enumerate(self.table):
            x = x + torch.matmul(rows[..., index * self.chunk : (index + 1) * self.chunk], part)

        for block in self.blocks:
            x = block(x, self.causal)

        return self.resizer(self.norm(x)).reshape(1, CONTEXT, FEATURES)


class Block(nn.Module):
    def __init__(self, state, name):
        super().__init__()
        self.norm1, self.norm2 = Norm(state, f"{name}.ln_1"), Norm(state, f"{name}.ln_2")
        self.attention = SelfAttention(state, f"{name}.attn", HEADS)
        self.expand, self.reduce = linear(state, f"{name}.mlp.c_fc"), linear(state, f"{name}.mlp.c_proj")

    def forward(self, x, causal):
        x = x + self.attention(self.norm1(x), causal)

        return x + self.reduce(gelu(self.expand(self.norm2(x))))
