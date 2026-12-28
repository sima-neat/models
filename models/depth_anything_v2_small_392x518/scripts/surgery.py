"""Fold Depth Anything V2 Small to static 392x518 shapes, and write a second folded graph with batched attention
projections."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
from utils import surgery_helpers as graph

INPUT = "pixel_values"
OUTPUT = "predicted_depth"
INPUT_SHAPE = [1, 3, 392, 518]
OUTPUT_SHAPE = [1, 392, 518]
# ViT-S patch tokens plus the class token: (392 / 14) * (518 / 14) + 1.
TOKENS = 1037


def prepare_model(source: Path, output_dir: Path) -> tuple[Path, Path]:
    """Write the folded graph and the folded graph with batched attention projections, and return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    folded_graph, batched_graph = output_dir / "folded.onnx", output_dir / "batched.onnx"
    model = fold(source)
    onnx.checker.check_model(model)
    onnx.save(model, folded_graph)
    # batched_attention_projections edits the model it receives, so the folded graph is saved first.
    model = batched_attention_projections(model)
    onnx.checker.check_model(model)
    onnx.save(model, batched_graph)
    return folded_graph, batched_graph


def fold(source: Path) -> onnx.ModelProto:
    """Fix the export's dynamic shapes to one 392x518 image and fold every shape computation."""
    from onnxsim import simplify

    # With fused Gemm, the compiler tries to reshape 384x384 attention weights to (384, 1037, 6, 64).
    model, valid = simplify(
        onnx.load(source),
        overwrite_input_shapes={INPUT: INPUT_SHAPE},
        skipped_optimizers=["fuse_matmul_add_bias_into_gemm_batched"],
    )
    graph.require(valid, "onnxsim could not validate the folded graph")
    model = onnx.shape_inference.infer_shapes(model)
    shapes = graph.shapes(model)
    graph.require(shapes.get(INPUT) == INPUT_SHAPE and shapes.get(OUTPUT) == OUTPUT_SHAPE, "input or output interface")
    unfolded = sorted({node.op_type for node in model.graph.node} & {"Shape", "ScatterND", "Range", "Where"})
    graph.require(not unfolded, f"shape computations survived folding: {unfolded}")
    return model


def batched_attention_projections(model: onnx.ModelProto) -> onnx.ModelProto:
    """Express all attention output projections as NLC MatMul with rank-three weights and bias.

    The frontend can otherwise fold the attention's token axis into its constant projection weights.
    Accept both the source's MatMul + Add and the simplifier's Reshape + Gemm + Reshape form.
    """
    replacements, removed = {}, set()
    for node, before, after, activation, weight_array, bias, replaced in graph.match_attention_projections(
        model, TOKENS
    ):
        prefix = node.name + "/batched"
        shape, weight = prefix + "/shape", prefix + "/weight"
        model.graph.initializer.extend(
            [
                numpy_helper.from_array(np.array([1, TOKENS, 384], np.int64), shape),
                numpy_helper.from_array(weight_array[None], weight),
            ]
        )
        replacements[before.name] = [
            helper.make_node("Reshape", [activation, shape], [prefix + "/input"], name=prefix + "/Reshape"),
            helper.make_node("MatMul", [prefix + "/input", weight], [prefix + "/result"], name=prefix + "/MatMul"),
            helper.make_node("Add", [prefix + "/result", bias], list(after.output), name=prefix + "/Add"),
        ]
        removed.update(replaced)
    graph.require(len(replacements) == 12, f"expected twelve attention output projections, found {len(replacements)}")
    return graph.replace_nodes(model, replacements, removed)
