"""Fuse each ViT-B/16 block's query, key and value projections into one, with the attention scale in its weights.

convert.py imports prepare_model and the graph's input and output names, and writes the fused graph as the
conversion output that compile.py compiles.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from utils import surgery_helpers as graph

INPUT = "pixel_values"
OUTPUT = "logits"
LAYERS = 12
HEAD_SIZE = 64
# The export scales query and key by HEAD_SIZE ** -0.25 each. Their product, 1/8, is a power of two, so it moves into
# the query weights and bias without rounding them.
ATTENTION_SCALE = np.float32(HEAD_SIZE**-0.5)
PROJECTIONS = ("query", "key", "value")


def prepare_model(source: Path, output_dir: Path) -> Path:
    """Fuse Q/K/V projections and fold attention scales across all 12 encoder blocks, returning the rewritten graph."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model = onnx.load(source)
    onnx.checker.check_model(model)
    graph.require([value.name for value in model.graph.input] == [INPUT], f"inputs {graph.shapes(model.graph.input)}")
    graph.require(
        [value.name for value in model.graph.output] == [OUTPUT], f"outputs {graph.shapes(model.graph.output)}"
    )

    # No onnxsim fold first: the attention blocks hold no shape arithmetic, and the Model Compiler's onnxsim 0.4 folds
    # only with its optimizer on, which also rewrites the projections matched here. The compiler takes the export's
    # remaining batch-size arithmetic as it is.
    for layer in range(LAYERS):
        fuse_attention_projections(model, layer)
    graph.prune_initializers(model)

    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)

    path = output_dir / "vit_b_16_fused_qkv.onnx"
    onnx.save(model, path)

    return path


def fuse_attention_projections(model: onnx.ModelProto, layer: int) -> None:
    """Replace the block's three projections and two scale multiplies with one projection and a Split."""
    prefix = f"/vit/encoder/layer.{layer}/attention/attention"
    indexed = graph.index(model)

    matmuls = [indexed.nodes.get(f"{prefix}/{projection}/MatMul") for projection in PROJECTIONS]
    adds = [indexed.nodes.get(f"{prefix}/{projection}/Add") for projection in PROJECTIONS]
    graph.require(all(matmuls) and all(adds), f"layer {layer} lacks a query, key or value MatMul and Add")
    graph.require(len({matmul.input[0] for matmul in matmuls}) == 1, f"layer {layer} projections read different inputs")

    weight_arrays, bias_arrays = [], []
    for matmul, add in zip(matmuls, adds, strict=True):
        weight_arrays.append(graph.constant_array(indexed, matmul.input[1], matmul.name))
        (bias_name,) = [name for name in add.input if name != matmul.output[0]]
        bias_arrays.append(graph.constant_array(indexed, bias_name, add.name))

    width = weight_arrays[0].shape[1]
    graph.require(all(w.shape == weight_arrays[0].shape for w in weight_arrays), f"layer {layer} projections differ")

    scales = match_attention_scales(indexed, adds[:2], layer)

    # Fold the 1/8 attention scale into the query weights and bias.
    weight_arrays[0] = weight_arrays[0] * ATTENTION_SCALE
    bias_arrays[0] = bias_arrays[0] * ATTENTION_SCALE

    names = {kind: f"{prefix}/qkv/{kind}" for kind in ("weight", "bias", "sizes", "MatMul", "Add", "Split")}
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.concatenate(weight_arrays, axis=1), names["weight"]),
            numpy_helper.from_array(np.concatenate(bias_arrays), names["bias"]),
            numpy_helper.from_array(np.asarray([width] * len(PROJECTIONS), np.int64), names["sizes"]),
        ]
    )
    fused = [
        onnx.helper.make_node(
            "MatMul", [matmuls[0].input[0], names["weight"]], [f"{names['MatMul']}_output_0"], name=names["MatMul"]
        ),
        onnx.helper.make_node(
            "Add", [f"{names['MatMul']}_output_0", names["bias"]], [f"{names['Add']}_output_0"], name=names["Add"]
        ),
        # The Split keeps each projection's original output name, so the head reshapes read it unchanged.
        onnx.helper.make_node(
            "Split",
            [f"{names['Add']}_output_0", names["sizes"]],
            [add.output[0] for add in adds],
            name=names["Split"],
            axis=-1,
        ),
    ]

    for scale, unscaled in scales:
        for consumer in indexed.consumers[scale.output[0]]:
            consumer.input[:] = [unscaled if name == scale.output[0] else name for name in consumer.input]

    removed = {node.name for node in [*matmuls, *adds]} | {scale.name for scale, _ in scales}
    graph.replace_nodes(model, matmuls[0].name, fused, removed)


def match_attention_scales(
    indexed: graph.GraphIndex, qk_adds: list[onnx.NodeProto], layer: int
) -> list[tuple[onnx.NodeProto, str]]:
    """Match the query and key scale Muls (Add -> Reshape -> Transpose -> Mul) and verify their product."""
    scales = []
    factors = []
    for add in qk_adds:
        reshaped = graph.only_consumer(indexed, add.output[0], "Reshape")
        transposed = graph.only_consumer(indexed, reshaped.output[0], "Transpose")
        scale = graph.only_consumer(indexed, transposed.output[0], "Mul")
        factor_names = [name for name in scale.input if name != transposed.output[0]]
        graph.require(len(factor_names) == 1, f"{scale.name} has no constant factor")
        factor = float(graph.constant_array(indexed, factor_names[0], scale.name).squeeze())
        scales.append((scale, transposed.output[0]))
        factors.append(factor)

    product = factors[0] * factors[1]
    graph.require(np.isclose(product, ATTENTION_SCALE, rtol=1e-6), f"layer {layer} scales attention by {product}")

    return scales
