"""Adapt the unmodified DA3-Small ONNX to the MLA. convert.py compares both outputs with the export and PyTorch.

QKV selection becomes fixed splits, camera-token assignment becomes concatenation,
and the final learned projection is split into separate depth/confidence rows.
"""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/surgery.py

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version
from model_utils.onnx_graph import prune
from onnx import helper
from preprocess import HEIGHT, WIDTH
from utils import surgery_helpers as graph

INPUT_SHAPES = {"image": [1, 3, HEIGHT, WIDTH]}
OUTPUT_SHAPES = {"depth": [1, 1, HEIGHT, WIDTH], "depth_conf": [1, 1, HEIGHT, WIDTH]}
INPUTS, OUTPUTS = tuple(INPUT_SHAPES), tuple(OUTPUT_SHAPES)
BLOCKS = 12


def prepare_model(source: Path, output_dir: Path) -> Path:
    """Rewrite the checked export for the MLA and write the validated graph to output_dir."""
    model = onnx.load(source)
    onnx.checker.check_model(model)
    graph.validate_interface(model, INPUT_SHAPES, OUTPUT_SHAPES)
    graph.require(not ({node.op_type for node in model.graph.node} & {"Constant", "Shape"}), "constant-folded source")
    names = [node.name for node in model.graph.node]
    graph.require(all(names) and len(set(names)) == len(names), "unique node names")
    # 1. Express the fixed camera-token overwrite without ScatterND.
    model = replace_camera_token(model)
    # 2. Keep attention's Q/K/V tensors within MLA's four-dimensional limit.
    model = split_attention_qkv(model)
    # 3. Produce depth/confidence directly, without layout moves or selector convolutions.
    model = split_output_projection(model)
    # 4. Remove identity and consecutive layout operations left by export and the rewrites.
    model = remove_redundant_layout_changes(model)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "depth_anything_3_small.onnx"
    onnx.save(model, path)
    validate_export(path)

    return path


def replace_camera_token(model):
    """Replace the one-view camera-token ScatterND with Slice + Concat.

    The first token is overwritten by a fixed learned token and every remaining
    patch token is retained. Concatenation expresses this without ScatterND.
    """
    shapes, constants, _, _ = graph.index(model)
    added, removed = {}, set()
    for node in model.graph.node:
        if node.op_type != "ScatterND":
            continue
        source, indices, update = node.input
        shape = shapes[source]
        graph.require(len(shape) == 4 and shape[:2] == [1, 1], "one-view camera-token tensor")
        graph.require(
            np.array_equal(constants[indices], np.zeros((1, 1, 1, 3), np.int64)), "camera token at index zero"
        )
        graph.require(constants[update].shape == (1, 1, 1, shape[3]), "one learned camera token")
        graph.require(graph.attributes(node).get("reduction", b"none") == b"none", "camera-token replacement")
        bounds = [
            graph.add_constant(model, f"{node.name}/{label}", np.array([value], np.int64))
            for label, value in (("start", 1), ("end", shape[2]), ("axis", 2))
        ]
        tail = f"{node.name}/patch_tokens"
        added[node.name] = [
            helper.make_node("Slice", [source, *bounds], [tail], name=f"{node.name}/Slice"),
            helper.make_node("Concat", [update, tail], list(node.output), name=f"{node.name}/Concat", axis=2),
        ]
        removed.add(node.name)
    graph.require(len(added) == 1, "one camera-token assignment")
    graph.replace_nodes(model, added, removed)
    return graph.finish(model)


def split_attention_qkv(model):
    """Split Q/K/V before reshaping, so attention never creates a five-dimensional tensor.

    Upstream packs [B, N, 3, heads, width], transposes, then gathers Q/K/V.
    Splitting the last channel axis first gives the same three [B, heads, N, width]
    tensors using only four-dimensional reshapes and transposes.
    """
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes, constants, producers, users = graph.index(model)
    added, removed = {}, set()
    for reshape, transpose, gathers, source, batch, tokens, heads, width in graph.match_qkv_blocks(
        model, shapes, constants, producers, users
    ):
        prefix = transpose.name.rsplit("/", 1)[0] + "/qkv_split"
        names = [f"{prefix}/{part}" for part in "qkv"]
        sizes = graph.add_constant(model, f"{prefix}/sizes", np.array([heads * width] * 3, np.int64))
        head_shape = graph.add_constant(
            model, f"{prefix}/head_shape", np.array([batch, tokens, heads, width], np.int64)
        )
        nodes = [helper.make_node("Split", [source, sizes], names, name=f"{prefix}/Split", axis=2)]
        for index, name in enumerate(names):
            nodes.append(helper.make_node("Reshape", [name, head_shape], [f"{name}/heads"], name=f"{name}/Reshape"))
            nodes.append(
                helper.make_node(
                    "Transpose",
                    [f"{name}/heads"],
                    [gathers[index].output[0]],
                    name=f"{name}/Transpose",
                    perm=[0, 2, 1, 3],
                )
            )
        added[reshape.name] = nodes
        removed.update({reshape.name, transpose.name, *(gather.name for gather in gathers.values())})
    graph.require(len(added) == BLOCKS, f"expected {BLOCKS} QKV blocks, found {len(added)}")
    graph.replace_nodes(model, added, removed)
    return graph.finish(model)


def split_output_projection(model):
    """Replace the two-channel head and its layout/selection tail with two learned projections.

    Upstream: Conv(32 -> 2) -> NHWC -> select depth/confidence -> exp / (exp + 1).
    Prepared: Conv(32 -> 1) -> exp, and Conv(32 -> 1) -> exp + 1, both in NCHW.
    Copying the original weight rows and biases preserves both outputs and avoids
    the extra quantized selector convolutions that AFE otherwise creates.
    """
    shapes, constants, producers, users = graph.index(model)
    projection, weight, bias, attributes, confidence_one, removed = graph.match_output_projection(
        shapes, constants, producers, users, HEIGHT, WIDTH
    )

    # Each convolution uses one original learned row. No new weights or calibration are introduced.
    nodes = []
    for index, output in enumerate(OUTPUTS):
        prefix = f"{projection.name}/{output}"
        weights = graph.add_constant(model, f"{prefix}/weight", weight[index : index + 1].copy())
        biases = graph.add_constant(model, f"{prefix}/bias", bias[index : index + 1].copy())
        logit, value = f"{prefix}/logit", f"{prefix}/exp"
        nodes.append(
            helper.make_node(
                "Conv", [projection.input[0], weights, biases], [logit], name=f"{prefix}/Conv", **attributes
            )
        )
        nodes.append(helper.make_node("Exp", [logit], [output if index == 0 else value], name=f"{prefix}/Exp"))
        if index == 1:
            nodes.append(helper.make_node("Add", [value, confidence_one], [output], name=f"{prefix}/Add"))
    graph.replace_nodes(model, {projection.name: nodes}, removed)
    return graph.finish(model)


def remove_redundant_layout_changes(model):
    """Collapse reshape and transpose chains, then remove identity Reshapes, Squeezes and Casts."""
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    values = (*model.graph.input, *model.graph.value_info, *model.graph.output)
    # No rewrite here changes what a value name holds, so one shape inference serves them all.
    shapes = {value.name: graph.shape(value) for value in values}
    floats = {value.name for value in values if value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT}
    producers = {}
    for node in model.graph.node:
        producer = producers.get(node.input[0]) if node.input else None
        if (
            node.op_type == "Reshape"
            and producer is not None
            and producer.op_type in ("Reshape", "Squeeze", "Unsqueeze")
        ):
            # A reshape reads only the row-major element order, which the previous reshape kept.
            node.input[0] = producer.input[0]
        elif node.op_type == "Transpose" and producer is not None and producer.op_type == "Transpose":
            first, second = graph.attributes(producer)["perm"], graph.attributes(node)["perm"]
            node.input[0] = producer.input[0]
            permutation = next(item for item in node.attribute if item.name == "perm")
            del permutation.ints[:]
            permutation.ints.extend(first[axis] for axis in second)
        for name in node.output:
            producers[name] = node
    prune(model)
    graph.remove_identity_nodes(model, shapes, floats)

    return graph.finish(model)


def validate_export(path):
    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)
    graph.validate_interface(model, INPUT_SHAPES, OUTPUT_SHAPES)
    require_onnx_opset_version(model)
    values = [*model.graph.input, *model.graph.output]
    graph.require(
        all(value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT for value in values), "float32 interface"
    )
    forbidden = {"Constant", "Shape", "Range", "ScatterND", "Einsum", "Sin", "Cos", "Gather"}
    graph.require(
        not ({node.op_type for node in model.graph.node} & forbidden), "static graph without dynamic selection"
    )
    shapes = [graph.shape(value) for value in (*model.graph.value_info, *model.graph.output)]
    graph.require(
        all(0 < len(shape) <= 4 and shape[0] == 1 and all(d > 0 for d in shape) for shape in shapes),
        "static batch-one tensors of at most four dimensions",
    )
