"""Look up, match and edit the DA3-Small ONNX graph for the rewrites in surgery.py."""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/utils/surgery_helpers.py

from __future__ import annotations

from collections import defaultdict

import numpy as np
import onnx
from onnx import helper, numpy_helper


def require(condition, message):
    if not condition:
        raise ValueError(f"Unsupported Depth Anything 3 graph: {message}")


def shape(value) -> list[int]:
    return [dimension.dim_value for dimension in value.type.tensor_type.shape.dim]


def attributes(node):
    return {attribute.name: helper.get_attribute_value(attribute) for attribute in node.attribute}


def validate_interface(model, input_shapes, output_shapes):
    """Require the graph's inputs and outputs to match the declared static shapes."""
    inputs = {value.name: shape(value) for value in model.graph.input}
    outputs = {value.name: shape(value) for value in model.graph.output}
    require(inputs == input_shapes and outputs == output_shapes, f"interface {inputs} -> {outputs}")


def index(model):
    """The graph's shapes and constants by tensor name, the node producing each tensor and the nodes reading it."""
    shapes = {value.name: shape(value) for value in (*model.graph.input, *model.graph.value_info, *model.graph.output)}
    constants = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    shapes.update({name: list(value.shape) for name, value in constants.items()})
    producers, users = {}, defaultdict(list)
    for node in model.graph.node:
        for name in node.output:
            producers[name] = node
        for name in node.input:
            if name:
                users[name].append(node)
    # A graph output is used outside the graph and must keep its producer.
    for value in model.graph.output:
        users[value.name].append(None)
    return shapes, constants, producers, users


def require_producer(producers, tensor, kind):
    node = producers.get(tensor)
    require(node is not None and node.op_type == kind, f"expected {kind} producing {tensor}")
    return node


def match_qkv_blocks(model, shapes, constants, producers, users):
    """Find every packed 5-D attention QKV Reshape -> Transpose -> Gather(0/1/2) block."""
    matches = []
    for transpose in model.graph.node:
        if transpose.op_type != "Transpose" or attributes(transpose).get("perm") != [2, 0, 3, 1, 4]:
            continue
        reshape = producers.get(transpose.input[0])
        require(reshape is not None and reshape.op_type == "Reshape", f"QKV reshape before {transpose.name}")
        require(users[reshape.output[0]] == [transpose], f"private QKV reshape {reshape.name}")
        batch, tokens, parts, heads, width = constants[reshape.input[1]].tolist()
        source = reshape.input[0]
        require(parts == 3 and shapes[source] == [batch, tokens, 3 * heads * width], f"QKV packing at {reshape.name}")
        gathers = {}
        for gather in users[transpose.output[0]]:
            require(
                gather is not None and gather.op_type == "Gather" and attributes(gather).get("axis", 0) == 0,
                f"axis-0 Gather after {transpose.name}",
            )
            gather_index = constants.get(gather.input[1])
            require(gather_index is not None and gather_index.shape == (), f"scalar Gather index at {gather.name}")
            require(int(gather_index) in (0, 1, 2) and int(gather_index) not in gathers, "distinct Q/K/V indices")
            gathers[int(gather_index)] = gather
        require(sorted(gathers) == [0, 1, 2], f"Q, K and V Gathers after {transpose.name}")
        matches.append((reshape, transpose, gathers, source, batch, tokens, heads, width))
    return matches


def match_output_projection(shapes, constants, producers, users, height, width):
    """Match and validate the two-channel Conv head and its NHWC depth/confidence selection tail."""
    depth_shape = require_producer(producers, "depth", "Reshape")
    depth_squeeze = require_producer(producers, depth_shape.input[0], "Squeeze")
    depth_exp = require_producer(producers, depth_squeeze.input[0], "Exp")
    depth_slice = require_producer(producers, depth_exp.input[0], "Slice")
    layout = require_producer(producers, depth_slice.input[0], "Transpose")
    projection = require_producer(producers, layout.input[0], "Conv")
    confidence_shape = require_producer(producers, "depth_conf", "Reshape")
    confidence_add = require_producer(producers, confidence_shape.input[0], "Add")
    confidence_exp = require_producer(producers, confidence_add.input[0], "Exp")
    confidence_gather = require_producer(producers, confidence_exp.input[0], "Gather")
    require(confidence_gather.input[0] == layout.output[0], "both outputs select from the same head")

    require(attributes(layout).get("perm") == [0, 2, 3, 1], "NCHW to NHWC head layout")
    require(
        [constants[name].tolist() for name in depth_slice.input[1:]] == [[0], [-1], [3], [1]],
        "depth selects NHWC channel zero",
    )
    require(constants[depth_squeeze.input[1]].tolist() == [3], "depth squeezes only the channel axis")
    require(
        attributes(confidence_gather).get("axis") == 3 and constants[confidence_gather.input[1]].tolist() == -1,
        "confidence selects the last NHWC channel",
    )
    require(constants[confidence_add.input[1]].item() == 1, "confidence is exp(logit) + 1")
    require(
        all(constants[node.input[1]].tolist() == [1, 1, height, width] for node in (depth_shape, confidence_shape)),
        "both outputs retain the full-resolution single-view shape",
    )
    require(len(projection.input) == 3, "final projection has a bias")
    weight, bias = (constants[name] for name in projection.input[1:])
    conv_attributes = attributes(projection)
    require(
        weight.shape == (2, 32, 1, 1)
        and bias.shape == (2,)
        and weight.dtype == bias.dtype == np.float32
        and conv_attributes.get("group", 1) == 1
        and shapes[projection.output[0]] == [1, 2, height, width],
        "full-resolution learned float32 32-to-2 projection",
    )
    tail = [
        projection,
        layout,
        depth_slice,
        depth_exp,
        depth_squeeze,
        depth_shape,
        confidence_gather,
        confidence_exp,
        confidence_add,
        confidence_shape,
    ]
    removed = {node.name for node in tail}
    require(
        all(user is None or user.name in removed for node in tail for user in users[node.output[0]]),
        "the output tail has no other consumers",
    )
    return projection, weight, bias, conv_attributes, confidence_add.input[1], removed


def add_constant(model, name, value):
    """Add an initializer and return its name."""
    model.graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))
    return name


def replace_nodes(model, added, removed):
    """Insert each replacement where the node it is keyed by stood, and drop the removed nodes."""
    nodes = []
    for node in model.graph.node:
        nodes.extend(added.get(node.name, []))
        if node.name not in removed:
            nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def bypass(model, node, producers, users, outputs) -> bool:
    """Remove a node whose output equals its first input; a graph output keeps its name."""
    source, result = node.input[0], node.output[0]
    if result in outputs:
        producer = producers.get(source)
        if producer is None or len(users[source]) != 1:
            return False
        producer.output[list(producer.output).index(source)] = result
    else:
        for user in users[result]:
            for position, name in enumerate(user.input):
                if name == result:
                    user.input[position] = source
    model.graph.node.remove(node)
    return True


def remove_identity_nodes(model, shapes, floats) -> None:
    """Bypass every Cast, Reshape, Squeeze or Unsqueeze that leaves its tensor unchanged, in place."""
    outputs = {value.name for value in model.graph.output}
    while True:
        _, _, producers, users = index(model)
        removed = False
        for node in model.graph.node:
            identity = (
                node.op_type == "Cast" and attributes(node)["to"] == onnx.TensorProto.FLOAT and node.input[0] in floats
            )
            identity |= (
                node.op_type in ("Reshape", "Squeeze", "Unsqueeze")
                and shapes.get(node.input[0]) is not None
                and shapes.get(node.input[0]) == shapes.get(node.output[0])
            )
            if identity and bypass(model, node, producers, users, outputs):
                removed = True
                break
        if not removed:
            return


def prune(model):
    """Drop nodes and initializers that no longer reach a graph output."""
    needed = {value.name for value in model.graph.output}
    kept = []
    for node in reversed(model.graph.node):
        if any(name in needed for name in node.output):
            kept.append(node)
            needed.update(node.input)
    del model.graph.node[:]
    model.graph.node.extend(reversed(kept))
    initializers = [value for value in model.graph.initializer if value.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)


def finish(model):
    """Drop what a rewrite left unused, infer the shapes again, and return the checked model."""
    prune(model)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model
