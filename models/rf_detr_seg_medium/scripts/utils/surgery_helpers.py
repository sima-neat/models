"""Graph lookups, pattern matching, checks and ONNX edits for RF-DETR Seg Medium's surgery.py.

quantize.py finds its BF16 regions with the same lookups. The module loads without ONNX Runtime or onnxsim. Every
matcher raises when the graph differs from the export it was written for.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import onnx
from onnx import helper, numpy_helper


@dataclass
class GraphIndex:
    """Lookups over one ONNX graph, built once per rewrite."""

    shapes: dict[str, list[int]]
    types: dict[str, int]
    constants: dict[str, np.ndarray]
    producers: dict[str, onnx.NodeProto]
    # A None reader marks a graph output.
    users: defaultdict[str, list[onnx.NodeProto | None]]

    def producer(self, value: str, kind: str) -> onnx.NodeProto:
        node = self.producers.get(value)
        require(node is not None and node.op_type == kind, f"expected {kind} producing {value}")

        return node

    def sole_reader(self, node: onnx.NodeProto, kind: str) -> onnx.NodeProto:
        following = self.users[node.output[0]]
        require(
            len(following) == 1 and following[0] is not None and following[0].op_type == kind,
            f"expected private {node.name} -> {kind}",
        )

        return following[0]

    def scalar(self, name: str) -> float | None:
        value = self.constants.get(name)
        return None if value is None or value.size != 1 else float(value.reshape(()))


@dataclass
class SelfAttention:
    """One decoder self-attention block: its tensors, sizes and the nodes a rewrite replaces."""

    name: str
    q: str
    k: str
    v: str
    # The scalar the attention scores are multiplied by.
    factor: str
    weight: str
    bias: str
    output: str
    heads: int
    tokens: int
    head_channels: int
    channels: int
    nodes: list[onnx.NodeProto]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported RF-DETR graph: {message}")


def attributes(node: onnx.NodeProto) -> dict[str, object]:
    return {attribute.name: helper.get_attribute_value(attribute) for attribute in node.attribute}


def value_shape(value: onnx.ValueInfoProto) -> list[int]:
    return [dimension.dim_value for dimension in value.type.tensor_type.shape.dim]


def index_graph(model: onnx.ModelProto) -> GraphIndex:
    values = (*model.graph.input, *model.graph.value_info, *model.graph.output)
    shapes = {value.name: value_shape(value) for value in values}
    types = {value.name: value.type.tensor_type.elem_type for value in (*model.graph.input, *model.graph.value_info)}
    constants = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}

    producers, users = {}, defaultdict(list)
    for node in model.graph.node:
        for name in node.output:
            producers[name] = node
        for name in node.input:
            users[name].append(node)
        if node.op_type == "Constant" and "value" in attributes(node):
            constants[node.output[0]] = numpy_helper.to_array(attributes(node)["value"])

    shapes.update({name: list(value.shape) for name, value in constants.items()})
    # Public intermediate outputs must never disappear or change interpretation.
    for value in model.graph.output:
        users[value.name].append(None)

    return GraphIndex(shapes=shapes, types=types, constants=constants, producers=producers, users=users)


def validate_interface(model: onnx.ModelProto, inputs: dict[str, list[int]], outputs: dict[str, list[int]]) -> None:
    actual_inputs = {value.name: value_shape(value) for value in model.graph.input}
    actual_outputs = {value.name: value_shape(value) for value in model.graph.output}

    if actual_inputs != inputs:
        raise ValueError(f"unexpected RF-DETR input interface: {actual_inputs}, expected {inputs}")

    if actual_outputs != outputs:
        raise ValueError(f"unexpected RF-DETR output interface: {actual_outputs}, expected {outputs}")


def fold_decoder_constants(decoder: onnx.ModelProto, input_shapes: dict[str, list[int]]) -> onnx.ModelProto:
    """Fold what the fixed boundary shapes make constant in the extracted decoder."""
    from onnxsim import simplify

    decoder, valid = simplify(
        decoder,
        overwrite_input_shapes=input_shapes,
        dynamic_input_shape=False,
        # Keep the mask projections' batched MatMul + Add for quantization instead of Gemm.
        skipped_optimizers=["fuse_matmul_add_bias_into_gemm_batched"],
    )
    if not valid:
        raise RuntimeError("RF-DETR decoder simplification failed validation")

    return decoder


def require_folded(model: onnx.ModelProto) -> None:
    # convert.py folds the export with onnxsim, because matching relies on static shapes and constants.
    unfolded = sorted({node.op_type for node in model.graph.node if node.op_type in ("Constant", "Shape")})
    require(not unfolded, f"source still has {unfolded} nodes; fold it with onnxsim first")


def require_unused_names(index: GraphIndex, prefix: str) -> None:
    require(not any(name.startswith(prefix) for name in (*index.producers, *index.constants)), "rewrite name collision")


def rename_value(model: onnx.ModelProto, old: str, new: str) -> None:
    """Edit the model: rename a value wherever it is produced, read or declared."""
    for node in model.graph.node:
        for values in (node.input, node.output):
            for position, value in enumerate(values):
                if value == old:
                    values[position] = new

    for value in (*model.graph.input, *model.graph.output, *model.graph.value_info):
        if value.name == old:
            value.name = new


def set_value_info(model: onnx.ModelProto, name: str, shape: list[int]) -> None:
    """Edit the model: declare a value as float32 with this shape."""
    for value in (*model.graph.input, *model.graph.output, *model.graph.value_info):
        if value.name == name:
            value.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
            del value.type.tensor_type.shape.dim[:]
            for size in shape:
                value.type.tensor_type.shape.dim.add(dim_value=size)
            return

    model.graph.value_info.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape))


def replace_uses(model: onnx.ModelProto, old: str, new: str) -> None:
    """Edit the model: make every reader of old read new."""
    require(old not in {value.name for value in model.graph.output}, f"cannot bypass public output {old}")
    for node in model.graph.node:
        for position, value in enumerate(node.input):
            if value == old:
                node.input[position] = new


def replace_nodes(
    model: onnx.ModelProto, replacements: dict[str, list[onnx.NodeProto]], replaced_outputs: set[str]
) -> None:
    """Edit the model: put each replacement where its output was produced, and drop the nodes it replaces."""
    nodes = []
    for original in model.graph.node:
        nodes.extend(replacements.get(original.output[0], []))
        if original.output[0] not in replaced_outputs:
            nodes.append(original)

    del model.graph.node[:]
    model.graph.node.extend(nodes)


def replace_permutation(node: onnx.NodeProto, old: list[int], new: list[int]) -> None:
    """Edit a Transpose: replace its permutation, which must be old."""
    require(attributes(node).get("perm") == old, f"unexpected permutation at {node.name}")
    attribute = next(a for a in node.attribute if a.name == "perm")
    del attribute.ints[:]
    attribute.ints.extend(new)


def scale_initializers(model: onnx.ModelProto, names: Iterable[str], factor: np.float32) -> None:
    """Edit the model: multiply float32 initializers by factor."""
    initializers = {value.name: value for value in model.graph.initializer}
    for name in names:
        array = numpy_helper.to_array(initializers[name])
        require(array.dtype == np.float32, f"float32 parameter {name}")
        initializers[name].CopyFrom(numpy_helper.from_array(array * factor, name))


def prune(model: onnx.ModelProto) -> onnx.ModelProto:
    """Drop what no longer reaches a graph output, infer every shape again, and return the checked model."""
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

    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)

    return model


def bypass(
    model: onnx.ModelProto,
    source_of: Callable[[GraphIndex, onnx.NodeProto], str | None],
    expected_counts: dict[str, int],
    description: str,
) -> onnx.ModelProto:
    """Return the model without the nodes whose result source_of finds in another value, checking their counts."""
    model = onnx.shape_inference.infer_shapes(model)
    index = index_graph(model)
    counts = defaultdict(int)

    for node in list(model.graph.node):
        source = source_of(index, node)
        if source is not None:
            replace_uses(model, node.output[0], source)
            counts[node.op_type] += 1

    require(dict(counts) == expected_counts, f"expected {description} {expected_counts}, found {dict(counts)}")

    return prune(model)


def noop_mask_source(index: GraphIndex, node: onnx.NodeProto) -> str | None:
    """Return the value a Where or ScatterND passes through unchanged. Any other mask is an error."""
    if node.op_type == "Where":
        condition, _, otherwise = node.input
        require(condition in index.constants, f"non-constant mask at {node.name}")
        require(not index.constants[condition].any(), f"mask at {node.name} selects elements")
        require(index.shapes.get(otherwise) == index.shapes.get(node.output[0]), f"broadcasting Where at {node.name}")

        return otherwise

    if node.op_type == "ScatterND":
        data, indices, updates = node.input
        require(data in index.constants and indices in index.constants, f"non-constant ScatterND {node.name}")
        require(index.shapes.get(updates) == index.shapes.get(data), f"partial ScatterND {node.name}")

        positions = index.constants[indices]
        grid = np.stack(np.meshgrid(*[np.arange(size) for size in positions.shape[:-1]], indexing="ij"), -1)
        require(
            positions.shape[:-1] == tuple(index.shapes[data][: positions.shape[-1]])
            and np.array_equal(positions, grid),
            f"ScatterND {node.name} does not overwrite every position in order",
        )

        return updates

    return None


def identity_source(index: GraphIndex, node: onnx.NodeProto) -> str | None:
    """Return the value a same-type Cast, a same-shape Expand or a Gather of one stacked slice repeats."""
    source = None
    if node.op_type == "Cast" and index.types.get(node.input[0]) == attributes(node)["to"]:
        source = node.input[0]
    elif node.op_type == "Expand" and index.shapes.get(node.input[0]) == index.shapes.get(node.output[0]):
        source = node.input[0]
    elif node.op_type == "Gather" and node.input[1] in index.constants and index.constants[node.input[1]].ndim == 0:
        source = stacked_slice(index, node)

    if source is not None:
        require(index.shapes.get(source) == index.shapes.get(node.output[0]), f"identity changes shape at {node.name}")

    return source


def stacked_slice(index: GraphIndex, gather: onnx.NodeProto) -> str | None:
    """Return the value a scalar Gather reads back from an Unsqueeze, or from a Concat of Unsqueezes."""
    rank = len(index.shapes[gather.input[0]])
    axis = attributes(gather).get("axis", 0) % rank
    position = int(index.constants[gather.input[1]])

    def singleton(name: str) -> str | None:
        unsqueeze = index.producers.get(name)
        if unsqueeze is None or unsqueeze.op_type != "Unsqueeze" or unsqueeze.input[1] not in index.constants:
            return None

        axes = [value % rank for value in index.constants[unsqueeze.input[1]].reshape(-1).tolist()]

        return unsqueeze.input[0] if axes == [axis] else None

    stacked = index.producers.get(gather.input[0])
    if stacked is None:
        return None

    if stacked.op_type == "Unsqueeze" and position in (0, -1):
        return singleton(gather.input[0])

    if stacked.op_type == "Concat" and attributes(stacked)["axis"] % rank == axis:
        pieces = [singleton(name) for name in stacked.input]
        if all(pieces):
            return pieces[position]

    return None


def proposal_boundary(
    model: onnx.ModelProto,
    feature_shape: list[int],
    score_shape: list[int],
    box_shape: list[int],
    proposal_shape: list[int],
) -> tuple[str, str, str, str]:
    """Return the features, proposal scores and boxes the encoder computes, and the proposals TopK selects.

    The match is by structure. The export already decodes all boxes before TopK.
    """
    index = index_graph(onnx.shape_inference.infer_shapes(model))
    topks = [node for node in model.graph.node if node.op_type == "TopK"]
    gathers = [node for node in model.graph.node if node.op_type == "GatherElements"]
    require(len(topks) == 1 and len(gathers) == 1, "one TopK and one GatherElements")

    topk, gather = topks[0], gathers[0]
    scores = index.producer(topk.input[0], "ReduceMax")
    require(index.shapes[scores.output[0]] == score_shape, "TopK scores shape")
    index.producer(gather.input[1], "Expand")
    require(
        index.shapes[gather.input[0]] == box_shape and index.shapes[gather.output[0]] == proposal_shape,
        "gathered proposal boxes",
    )

    features = [
        name
        for node in model.graph.node
        if "/backbone/" in node.name
        for name in node.output
        if index.shapes.get(name) == feature_shape
        and any(user is not None and "/backbone/" not in user.name for user in index.users[name])
    ]
    require(len(features) == 1, f"one backbone feature map crosses the cut, found {features}")

    return features[0], scores.output[0], gather.input[0], gather.output[0]


def attention_softmaxes(model: onnx.ModelProto, scope: str) -> list[onnx.NodeProto]:
    return [node for node in model.graph.node if node.op_type == "Softmax" and scope in node.name]


def scaled_scores(index: GraphIndex, softmax: onnx.NodeProto) -> tuple[onnx.NodeProto, str]:
    """Return the Q x K MatMul a softmax reads through one private scalar Mul, and the name of that scalar."""
    scale = index.producer(softmax.input[0], "Mul")
    require(index.sole_reader(scale, "Softmax") is softmax, "private score scale")
    scores, factor = scale.input if index.scalar(scale.input[1]) is not None else scale.input[::-1]
    require(index.scalar(factor) is not None, f"scalar score scale at {scale.name}")
    qk = index.producer(scores, "MatMul")
    require(index.sole_reader(qk, "Mul") is scale, "private attention scores")

    return qk, factor


def window_attention_blocks(model: onnx.ModelProto, blocks: int) -> list[tuple[onnx.NodeProto, ...]]:
    """Return the Q, K, V and output Transposes of each backbone block that attends within windows."""
    index = index_graph(model)
    matched = []
    for softmax in attention_softmaxes(model, "/backbone/"):
        require(attributes(softmax).get("axis", -1) in (-1, 3), "last-axis softmax required")
        qk, _ = scaled_scores(index, softmax)
        windows, heads, tokens, head_channels = index.shapes[qk.input[0]]
        if windows == 1:
            continue  # Global attention already has no window/head interchange.

        pv = index.sole_reader(softmax, "MatMul")
        require(pv.input[0] == softmax.output[0], "probabilities must be the left PV operand")
        q, k = (index.producers.get(name) for name in qk.input)
        v = index.producers.get(pv.input[1])
        output = index.sole_reader(pv, "Transpose")

        for node, consumer in ((q, qk), (k, qk), (v, pv)):
            require(node is not None and node.op_type == "Transpose", "Q/K/V come from Transposes")
            require(index.sole_reader(node, consumer.op_type) is consumer, f"shared {node.name}")
            require(
                index.shapes.get(node.input[0]) == [windows, tokens, heads, head_channels],
                f"producer shape at {node.name}",
            )
        require(index.shapes.get(k.output[0]) == [windows, heads, head_channels, tokens], "K shape")
        matched.append((q, k, v, output))

    require(len(matched) == blocks, f"expected {blocks} window blocks, found {len(matched)}")

    return matched


def query_projections(
    model: onnx.ModelProto, blocks: int
) -> list[tuple[onnx.NodeProto, onnx.NodeProto, float, tuple[str, str]]]:
    """Return each backbone block's softmax, Q x K MatMul, score scale, and the Q projection's weight and bias."""
    index = index_graph(model)
    initializers = {value.name for value in model.graph.initializer}
    matched = []
    for softmax in attention_softmaxes(model, "/backbone/"):
        qk, factor = scaled_scores(index, softmax)

        # Q = Transpose(Reshape(Add(bias, MatMul(hidden, weight)))).
        transpose = index.producer(qk.input[0], "Transpose")
        reshape = index.producer(transpose.input[0], "Reshape")
        add = index.producer(reshape.input[0], "Add")
        bias = next((name for name in add.input if name in initializers), None)
        projection = index.producer(next(name for name in add.input if name != bias), "MatMul")
        weight = projection.input[1]
        for node, consumer in ((transpose, qk), (reshape, transpose), (add, reshape), (projection, add)):
            require(index.sole_reader(node, consumer.op_type) is consumer, f"private Q path at {node.name}")

        for name in (weight, bias):
            require(name in initializers and len(index.users[name]) == 1, f"private Q parameter at {projection.name}")
        matched.append((softmax, qk, index.scalar(factor), (weight, bias)))

    require(len(matched) == blocks, f"expected {blocks} backbone attention blocks, found {len(matched)}")

    return matched


def gelu_blocks(
    model: onnx.ModelProto, blocks: int
) -> list[tuple[onnx.NodeProto, str, onnx.NodeProto, onnx.NodeProto, tuple[str, str, str]]]:
    """Return each backbone MLP's Erf, its hidden activation h, the GELU gate, the fc2 MatMul and its parameters.

    The exporter writes GELU as 0.5 h (1 + erf(h / sqrt(2))). The parameters are the fc1 weight, the fc1 bias and
    the fc2 weight.
    """
    index = index_graph(model)
    initializers = {value.name for value in model.graph.initializer}
    matched = []
    for erf in model.graph.node:
        if erf.op_type != "Erf" or "/backbone/" not in erf.name:
            continue

        divide = index.producer(erf.input[0], "Div")
        require(index.sole_reader(divide, "Erf") is erf, f"private GELU scale at {divide.name}")
        hidden, divisor = divide.input
        divisor_value = index.scalar(divisor)
        require(
            divisor_value is not None and np.isclose(divisor_value, math.sqrt(2)),
            f"GELU divides by sqrt(2) at {divide.name}",
        )

        shift = index.sole_reader(erf, "Add")
        one = next(name for name in shift.input if name != erf.output[0])
        require(index.scalar(one) == 1.0, f"GELU adds one at {shift.name}")
        gate = index.sole_reader(shift, "Mul")
        require(sorted(gate.input) == sorted([hidden, shift.output[0]]), f"GELU gate at {gate.name}")
        halve = index.sole_reader(gate, "Mul")
        half = next(name for name in halve.input if name != gate.output[0])
        require(index.scalar(half) == 0.5, f"GELU halves at {halve.name}")
        fc2 = index.sole_reader(halve, "MatMul")
        require(fc2.input[0] == halve.output[0], f"GELU feeds the fc2 left operand at {fc2.name}")

        # hidden = Add(bias, MatMul(x, weight)), used only by the GELU.
        require(
            sorted(node.name for node in index.users[hidden]) == sorted([divide.name, gate.name]),
            f"private fc1 output {hidden}",
        )
        add = index.producer(hidden, "Add")
        bias = next((name for name in add.input if name in initializers), None)
        fc1 = index.producer(next(name for name in add.input if name != bias), "MatMul")
        require(index.sole_reader(fc1, "Add") is add, f"private fc1 product at {fc1.name}")

        parameters = (fc1.input[1], bias, fc2.input[1])
        for name in parameters:
            require(name in initializers and len(index.users[name]) == 1, f"private MLP parameter {name}")
        matched.append((erf, hidden, gate, fc2, parameters))

    require(len(matched) == blocks, f"expected {blocks} backbone GELUs, found {len(matched)}")

    return matched


def self_attention_blocks(model: onnx.ModelProto, index: GraphIndex, layers: int) -> list[SelfAttention]:
    """Return each decoder layer's batch-one self-attention, from its Q, K and V to its projected output."""
    matched = []
    for softmax in attention_softmaxes(model, "/self_attn/"):
        require(attributes(softmax).get("axis", -1) in (-1, 3), "last-axis softmax required")
        qk, factor = scaled_scores(index, softmax)
        scale = index.producer(softmax.input[0], "Mul")
        pv = index.sole_reader(softmax, "MatMul")
        require(pv.input[0] == softmax.output[0], "probabilities must be the left PV operand")
        merge = index.sole_reader(pv, "Transpose")

        # onnxsim may merge the [1, T, H*D] and [T, H*D] reshapes into one.
        flattening = [index.sole_reader(merge, "Reshape")]
        while (
            (following := index.users[flattening[-1].output[0]])
            and following[0] is not None
            and following[0].op_type == "Reshape"
        ):
            flattening.append(index.sole_reader(flattening[-1], "Reshape"))

        projection, restore, weight, bias = attention_projection(index, flattening[-1])

        q, k = qk.input
        v = pv.input[1]
        shape = index.shapes.get(q, [])
        require(len(shape) == 4 and min(shape) > 0, "static decoder Q shape required")
        batch, heads, tokens, head_channels = shape
        require(
            batch == 1 and index.shapes.get(k) == [1, heads, head_channels, tokens] and index.shapes.get(v) == shape,
            "expected batch-one equal-head self-attention",
        )
        width = heads * head_channels
        require(
            attributes(merge).get("perm") == [0, 2, 1, 3]
            and index.shapes.get(flattening[-1].output[0]) in ([tokens, width], [1, tokens, width]),
            "unexpected head merge",
        )

        require(weight in index.constants and bias in index.constants, "constant projection weight/bias required")
        channels = index.constants[weight].shape[1]
        require(
            index.constants[weight].shape[0] == width and index.constants[bias].shape == (channels,),
            "projection shape mismatch",
        )
        require(index.shapes.get(restore.output[0]) == [1, tokens, channels], "restored sequence shape")

        matched.append(
            SelfAttention(
                name=softmax.name,
                q=q,
                k=k,
                v=v,
                factor=factor,
                weight=weight,
                bias=bias,
                output=restore.output[0],
                heads=heads,
                tokens=tokens,
                head_channels=head_channels,
                channels=channels,
                nodes=[qk, scale, softmax, pv, merge, *flattening, projection, restore],
            )
        )

    require(len(matched) == layers, f"expected {layers} decoder self-attention blocks, found {len(matched)}")

    return matched


def attention_projection(index: GraphIndex, flatten: onnx.NodeProto) -> tuple[onnx.NodeProto, onnx.NodeProto, str, str]:
    """Return the output projection after the merged heads, the node that ends it, and its weight and bias names."""
    # The projection is Gemm + Reshape when onnxsim fuses its bias, or MatMul + Add when it does not.
    following = index.users[flatten.output[0]]
    require(len(following) == 1 and following[0] is not None, f"private {flatten.name} projection")
    projection = following[0]
    if projection.op_type == "Gemm":
        options = attributes(projection)
        require(
            options.get("alpha", 1) == options.get("beta", 1) == 1
            and options.get("transA", 0) == 0
            and options.get("transB", 0) == 0
            and len(projection.input) == 3,
            "unsupported Gemm",
        )

        return projection, index.sole_reader(projection, "Reshape"), projection.input[1], projection.input[2]

    require(projection.op_type == "MatMul", f"expected Gemm or MatMul after {flatten.name}")
    add = index.sole_reader(projection, "Add")
    bias = next(name for name in add.input if name != projection.output[0])

    return projection, add, projection.input[1], bias


def query_sine_embedding(
    model: onnx.ModelProto, index: GraphIndex
) -> tuple[onnx.NodeProto, str, list[tuple[int, float, np.ndarray]]]:
    """Return the Concat that ends the decoder's query embedding, its [1, queries, 4] coordinates, and its blocks.

    Each block embeds one coordinate c as interleaved sin(c s / t) and cos(c s / t). A block is the coordinate's
    column, the scale s and the temperatures t.
    """
    concats = [
        node
        for node in model.graph.node
        if node.op_type == "Concat"
        and len(node.input) == 4
        and all(
            index.producers.get(name) is not None and index.producers[name].op_type == "Reshape" for name in node.input
        )
        and all(
            index.producers.get(index.producers[name].input[0]) is not None
            and index.producers[index.producers[name].input[0]].op_type == "Concat"
            for name in node.input
        )
    ]
    require(len(concats) == 1, f"one query sine embedding, found {len(concats)}")

    embedding = concats[0]
    width = index.shapes[embedding.input[0]][-1]
    coordinates, split = None, None
    blocks = []
    for name in embedding.input:
        interleave = index.producer(index.producers[name].input[0], "Concat")
        angles = interleaved_angles(index, interleave)

        divide = index.producer(angles, "Div")
        scale = index.producer(divide.input[0], "Mul")
        factor = index.scalar(scale.input[1])
        temperatures = index.constants.get(divide.input[1])
        require(
            factor is not None and temperatures is not None and temperatures.shape == (width,),
            f"angle scale at {scale.name}",
        )

        coordinate = scale.input[0]
        restore = index.producers.get(coordinate)
        if restore is not None and restore.op_type == "Unsqueeze":
            # Older onnxsim keeps Squeeze -> Unsqueeze around each coordinate, which is a no-op for equal shapes.
            squeeze = index.producer(restore.input[0], "Squeeze")
            require(
                index.shapes[squeeze.input[0]] == index.shapes[coordinate], f"identity squeeze pair at {restore.name}"
            )
            coordinate = squeeze.input[0]

        source = index.producer(coordinate, "Split")
        require(split in (None, source), "one coordinate split")
        split, coordinates = source, source.input[0]
        require(index.shapes[coordinates] == [1, index.shapes[coordinates][1], 4], f"four coordinates at {source.name}")
        blocks.append((list(source.output).index(coordinate), factor, temperatures))

    return embedding, coordinates, blocks


def interleaved_angles(index: GraphIndex, interleave: onnx.NodeProto) -> str:
    """Return the angles whose even columns a Sin and whose odd columns a Cos reads, before the two interleave."""
    require(
        len(interleave.input) == 2 and index.shapes[interleave.output[0]][-1] == 2,
        f"sin/cos pair at {interleave.name}",
    )

    angles = None
    for offset, (wrap, kind) in enumerate(zip(interleave.input, ("Sin", "Cos"))):
        trig = index.producer(index.producer(wrap, "Unsqueeze").input[0], kind)
        take = index.producer(trig.input[0], "Slice")
        start, _, axis, step = (int(index.constants[value].reshape(-1)[0]) for value in take.input[1:5])
        require(start == offset and step == 2 and axis in (-1, 2), f"interleaved slice at {take.name}")
        require(angles in (None, take.input[0]), f"shared angles for {interleave.name}")
        angles = take.input[0]

    return angles
