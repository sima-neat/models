"""Checkpoint shape table for DINOv3 ViT-S+/16's surgery.py."""

from __future__ import annotations


def weight_shapes(
    *,
    hidden_size: int,
    mlp_size: int,
    depth: int,
    patch_size: int,
    patches: int,
    registers: int,
    head_size: int,
    rotary_embedding: str,
) -> dict[str, list[int]]:
    shapes = {
        "cls_token": [1, 1, hidden_size],
        "reg_token": [1, registers, hidden_size],
        "patch_embed.proj.weight": [hidden_size, 3, patch_size, patch_size],
        "patch_embed.proj.bias": [hidden_size],
        "norm.weight": [hidden_size],
        "norm.bias": [hidden_size],
        rotary_embedding: [patches, 2 * head_size],
    }
    for index in range(depth):
        block = {
            "norm1.weight": [hidden_size],
            "norm1.bias": [hidden_size],
            "attn.qkv.weight": [3 * hidden_size, hidden_size],
            "attn.proj.weight": [hidden_size, hidden_size],
            "attn.proj.bias": [hidden_size],
            "gamma_1": [hidden_size],
            "gamma_2": [hidden_size],
            "norm2.weight": [hidden_size],
            "norm2.bias": [hidden_size],
            "mlp.fc1_g.weight": [mlp_size, hidden_size],
            "mlp.fc1_g.bias": [mlp_size],
            "mlp.fc1_x.weight": [mlp_size, hidden_size],
            "mlp.fc1_x.bias": [mlp_size],
            "mlp.fc2.weight": [hidden_size, mlp_size],
            "mlp.fc2.bias": [hidden_size],
        }
        shapes.update({f"blocks.{index}.{name}": shape for name, shape in block.items()})

    return shapes
