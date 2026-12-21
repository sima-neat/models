"""Checkpoint shape table and ONNX export checks for DINOv3 ViT-S+/16's surgery.py."""

from __future__ import annotations

from pathlib import Path

import onnx
from model_registry.dependencies import require_onnx_opset_version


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
    """The expected shape of every load_weights entry: timm's DINOv3 ViT-S+/16 state dict and the rotary embedding."""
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


def fold_constants(path: Path) -> None:
    """Fold static constants in the exported ONNX graph without running onnxsim's optimizer."""
    from onnxsim import simplify

    model, valid = simplify(onnx.load(path), perform_optimization=False)
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded DINOv3 export")
    onnx.save(model, path)


def validate_export(path: Path, interface: dict[str, list[int]]) -> None:
    """Check the exported ONNX opset, input/output shapes and dtypes, and absence of dynamic shape ops."""
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)

    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(interface):
        raise ValueError(f"Expected inputs and outputs {list(interface)}")

    for value in values:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != interface[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}")

    dynamic = sorted({node.op_type for node in model.graph.node if node.op_type in {"Shape", "Size", "If", "Loop"}})
    if dynamic:
        raise ValueError(f"The folded export still computes shapes or control flow: {dynamic}")
