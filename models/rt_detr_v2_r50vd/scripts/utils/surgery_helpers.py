"""Graph matching, checks and ONNX edits for RT-DETRv2 R50vd's surgery.py."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

IMAGE_SIZE = 640
QUERY_COUNT = 300
CLASSES = 80
# Decoder width, attention heads and the channels each head samples.
WIDTH = 256
HEADS = 8
HEAD_CHANNELS = WIDTH // HEADS
# The three feature levels, at strides 8, 16 and 32, in attention-memory order, and the
# sampling points each level takes per query and head.
LEVELS = tuple((IMAGE_SIZE // stride, IMAGE_SIZE // stride) for stride in (8, 16, 32))
POINTS = (4, 4, 4)
TOKENS = sum(height * width for height, width in LEVELS)
INDEX_ROUTING = {"Identity", "Unsqueeze", "Reshape", "Expand", "Tile"}


@dataclass(frozen=True)
class GraphIndex:
    """Lookups over one ONNX graph: typed values, each value's producer and readers, and constants."""

    model: onnx.ModelProto
    values: dict[str, onnx.ValueInfoProto]
    producers: dict[str, onnx.NodeProto]
    users: dict[str, list[onnx.NodeProto]]
    constants: dict[str, np.ndarray]

    def shape(self, name):
        return shape(self.values[name]) if name in self.values else None

    def matches(self, name, dimensions, dtype=TensorProto.FLOAT):
        return self.shape(name) == dimensions and self.values[name].type.tensor_type.elem_type == dtype

    def producer(self, name, op_type):
        node = self.producers.get(name)
        require(node is not None and node.op_type == op_type, f"expected {op_type} producing {name}")
        return node

    def sole_user(self, node, op_type):
        readers = self.users.get(node.output[0], [])
        require(len(readers) == 1 and readers[0].op_type == op_type, f"expected {node.name} -> one {op_type}")
        return readers[0]


def require(condition, message):
    if not condition:
        raise ValueError(f"Unsupported RT-DETRv2 graph: {message}")


def attrs(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def shape(value):
    dims = value.type.tensor_type.shape.dim
    return tuple(d.dim_value for d in dims) if all(d.HasField("dim_value") for d in dims) else None


def index(model):
    values = {v.name: v for v in (*model.graph.input, *model.graph.output, *model.graph.value_info)}
    producers = {name: node for node in model.graph.node for name in node.output}
    users = {}
    for node in model.graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node)
    constants = {v.name: numpy_helper.to_array(v) for v in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Constant" and "value" in attrs(node):
            constants[node.output[0]] = numpy_helper.to_array(attrs(node)["value"])
    return GraphIndex(model, values, producers, users, constants)


def extract(model, inputs, outputs):
    """Extract a subgraph with inferred intermediate shapes.

    onnx 1.17's Extractor inferred shapes itself, while later releases keep only existing value_info.
    """
    return onnx.utils.Extractor(onnx.shape_inference.infer_shapes(model)).extract_model(inputs, outputs)


def validate_source(model, model_id, input_shape, outputs):
    metadata = {p.key: p.value for p in model.metadata_props}
    require(metadata.get("model_id") == model_id, "model identity mismatch")
    require(
        metadata.get("box_format") == "normalized_cxcywh" and metadata.get("class_output") == "logits",
        "unexpected public output semantics",
    )
    opset = onnx_opset_version()
    require([(x.domain, x.version) for x in model.opset_import] == [("", opset)], f"expected ONNX opset {opset}")
    require(
        {x.name: shape(x) for x in model.graph.input} == {"input": input_shape},
        "expected static batch-one 640 RGB input",
    )
    require(
        [(x.name, shape(x)) for x in model.graph.output] == list(outputs.items()),
        "unexpected public output shapes/order",
    )
    require(
        all(x.type.tensor_type.elem_type == TensorProto.FLOAT for x in (*model.graph.input, *model.graph.output)),
        "expected float32 public I/O",
    )
    onnx.checker.check_model(model)


def infer_and_freeze_shapes(model):
    """Use existing symbolic inference without merging/guessing unknown dimensions."""
    from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

    source = deepcopy(model)
    operations = [x.SerializeToString() for x in source.graph.node]
    weights = [x.SerializeToString() for x in source.graph.initializer]
    inferred = SymbolicShapeInference.infer_shapes(source, auto_merge=False, guess_output_rank=False)
    require(operations == [x.SerializeToString() for x in inferred.graph.node], "shape inference changed operations")
    require(weights == [x.SerializeToString() for x in inferred.graph.initializer], "shape inference changed weights")
    values = index(inferred).values
    for node in inferred.graph.node:
        if node.op_type != "Shape" or node.input[0] not in values:
            continue
        dimensions = shape(values[node.input[0]])
        if dimensions is None:
            continue
        attributes = attrs(node)
        dimensions = dimensions[attributes.get("start", 0) : attributes.get("end", len(dimensions))]
        output, name = node.output[0], node.name
        node.CopyFrom(
            helper.make_node(
                "Constant", [], [output], name=name, value=numpy_helper.from_array(np.asarray(dimensions, np.int64))
            )
        )

    return inferred


def ancestors(value, producers, stops=()):
    seen, pending = set(), [value]
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        if name not in stops and name in producers:
            pending.extend(producers[name].input)
    return seen


def follows_indices(value, root, producers):
    while value != root:
        node = producers.get(value)
        if node is None or node.op_type not in INDEX_ROUTING:
            return False
        value = node.input[0]
    return True


def rename(model, mapping):
    for node in model.graph.node:
        for fields in (node.input, node.output):
            for i, name in enumerate(fields):
                fields[i] = mapping.get(name, name)
    for value in (*model.graph.input, *model.graph.output, *model.graph.value_info):
        value.name = mapping.get(value.name, value.name)


def _constant_scalar(graph, name):
    """The value of a scalar the frozen graph computes from constants alone."""
    if name in graph.constants:
        value = graph.constants[name]
    else:
        value = ReferenceEvaluator(extract(graph.model, [], [name])).run(None, {})[0]
    require(np.asarray(value).size == 1, f"expected a scalar constant: {name}")
    return int(np.asarray(value).reshape(()))


def int64(name, values):
    return numpy_helper.from_array(np.asarray(values, np.int64), name)


def splice(model, old, new_nodes, initializers):
    """Replace the node producing a tensor with new nodes that produce the same name."""
    nodes = list(model.graph.node)
    position = [node.name for node in nodes].index(old.name)
    nodes[position].output[0] = old.output[0] + "/upstream"
    del model.graph.node[:]
    model.graph.node.extend(nodes[:position] + new_nodes + nodes[position:])
    model.graph.initializer.extend(initializers)


def prune(model):
    """Drop nodes and initializers that no longer reach an output while keeping public inputs and outputs."""
    model = extract(model, [v.name for v in model.graph.input], [v.name for v in model.graph.output])
    onnx.checker.check_model(model, full_check=True)
    return model


def proposal_boundary(model, outputs):
    """Find the tensors on either side of the CPU's top-300 selection."""
    graph = index(model)
    scores, indices = _proposal_selector(graph)
    content, references = _proposal_gathers(graph, indices)
    memory = _attention_memory(graph, scores, content, references)

    backbone_outputs = [memory, content.input[0], scores, references.input[0]]
    decoder_inputs = [memory, content.output[0], references.output[0]]
    needed = set().union(*(ancestors(name, graph.producers, decoder_inputs) for name in outputs))
    require("input" not in needed, "decoder retains a backbone dependency")
    require(all(name in needed for name in decoder_inputs), "unused decoder boundary")

    return backbone_outputs, decoder_inputs


def validate_split(backbone, decoder):
    require(not any(n.op_type == "GatherElements" for n in decoder.graph.node), "unresolved dynamic gather")
    require(not any(n.op_type == "TopK" for n in backbone.graph.node), "proposal selection remained in backbone")
    for component in (backbone, decoder):
        onnx.checker.check_model(component, full_check=True)


def _proposal_selector(graph):
    constants = graph.constants
    topks = [
        n
        for n in graph.model.graph.node
        if n.op_type == "TopK"
        and n.input[1] in constants
        and constants[n.input[1]].size == 1
        and constants[n.input[1]].item() == QUERY_COUNT
    ]
    require(len(topks) == 1, "expected one Top300 proposal selector")
    topk = topks[0]
    require(
        attrs(topk).get("axis", -1) == 1 and attrs(topk).get("largest", 1) == 1 and attrs(topk).get("sorted", 1) == 1,
        "unexpected Top300 attributes",
    )
    scores, indices = topk.input[0], topk.output[1]
    require(
        graph.matches(scores, (1, TOKENS)) and graph.matches(indices, (1, QUERY_COUNT), TensorProto.INT64),
        "unexpected proposal count or Top300 index type",
    )

    return scores, indices


def _proposal_gathers(graph, indices):
    gathers = [
        n
        for n in graph.model.graph.node
        if n.op_type == "GatherElements" and follows_indices(n.input[1], indices, graph.producers)
    ]
    require(len(gathers) == 2, "expected exactly two Top300 gathers")
    by_width = {}
    for node in gathers:
        require(attrs(node).get("axis", 0) == 1, "unexpected proposal gather axis")
        dimensions = graph.shape(node.input[0])
        require(dimensions in ((1, TOKENS, WIDTH), (1, TOKENS, 4)), "unexpected gathered tensor shape")
        size = dimensions[-1]
        require(
            size not in by_width and graph.matches(node.output[0], (1, QUERY_COUNT, size)), "ambiguous gathered content"
        )
        require(
            graph.matches(node.input[1], (1, QUERY_COUNT, size), TensorProto.INT64), "unexpected gather index layout"
        )
        by_width[size] = node

    # Prove the permitted routing copies each selected index across its last axis.
    # Shape freezing removes all model-data dependencies from this tiny integer graph.
    index_graph = extract(graph.model, [indices], [n.input[1] for n in gathers])
    require([x.name for x in index_graph.graph.input] == [indices], "index expansion depends on model data")
    expected_indices = np.arange(QUERY_COUNT, dtype=np.int64)[None]
    expanded = ReferenceEvaluator(index_graph).run(None, {indices: expected_indices})
    for node, actual in zip(gathers, expanded, strict=True):
        expected = np.broadcast_to(expected_indices[..., None], (1, QUERY_COUNT, graph.shape(node.input[0])[-1]))
        require(np.array_equal(actual, expected), "index routing changes proposal order or values")

    return by_width[WIDTH], by_width[4]


def _attention_memory(graph, scores, content, references):
    """Validate how the backbone derives proposal scores and references from the three feature levels."""
    producers = graph.producers
    scorer = producers.get(scores)
    require(
        scorer is not None
        and scorer.op_type == "ReduceMax"
        and attrs(scorer).get("axes") in ([-1], [2])
        and attrs(scorer).get("keepdims", 1) == 0
        and graph.matches(scorer.input[0], (1, TOKENS, CLASSES)),
        "expected maximum raw class logit",
    )
    reference_add = producers.get(references.input[0])
    require(
        reference_add is not None and reference_add.op_type == "Add",
        "expected unactivated bbox-plus-anchor reference logits",
    )
    require(
        sum(content.input[0] in ancestors(x, producers) for x in reference_add.input) == 1,
        "expected one content-dependent bbox delta and one independent anchor",
    )

    level_shapes = [(1, height * width, WIDTH) for height, width in LEVELS]
    memory_candidates = [
        n
        for n in graph.model.graph.node
        if n.op_type == "Concat"
        and attrs(n).get("axis") == 1
        and graph.matches(n.output[0], (1, TOKENS, WIDTH))
        and [graph.shape(x) for x in n.input] == level_shapes
    ]
    require(len(memory_candidates) == 1, "expected one ordered multi-level attention memory")
    memory = memory_candidates[0].output[0]
    require(
        memory != content.input[0] and memory in ancestors(content.input[0], producers),
        "query content must be transformed from attention memory",
    )
    require(
        producers.get(content.input[0]) is not None and producers[content.input[0]].op_type == "LayerNormalization",
        "expected transformed query normalization",
    )
    require(content.input[0] in ancestors(scores, producers), "proposal scores do not use query content")
    require(
        content.input[0] in ancestors(references.input[0], producers), "proposal references do not use query content"
    )

    return memory


def attention_layers(model, layers):
    """Find the sampled values, grids and weights for each decoder layer."""
    graph = index(model)
    concats = {}
    for node in model.graph.node:
        if node.op_type == "GridSample":
            reader = graph.sole_user(node, "Concat")
            require(attrs(reader).get("axis") in (-1, 3), "expected the sampled levels concatenated last")
            concats[reader.name] = reader
    require(len(concats) == layers, f"expected {layers} deformable-attention samplings")

    for concat in concats.values():
        yield _attention_levels(graph, concat)


def _attention_levels(graph, concat):
    """Match one deformable-attention sampling: its value, grid and weight tensors and level spans."""
    samples = [graph.producer(name, "GridSample") for name in concat.input]
    require(len(samples) == len(LEVELS), "expected one GridSample per feature level")
    mul = graph.sole_user(concat, "Mul")
    reduce = graph.sole_user(mul, "ReduceSum")
    reshape = graph.sole_user(reduce, "Reshape")
    transpose = graph.sole_user(reshape, "Transpose")
    total = sum(POINTS)
    require(
        graph.shape(concat.output[0]) == (HEADS, HEAD_CHANNELS, QUERY_COUNT, total)
        and attrs(reduce).get("keepdims", 1) == 0
        and reduce.input[1] in graph.constants
        and graph.constants[reduce.input[1]].tolist() in ([-1], [3])
        and graph.shape(reduce.output[0]) == (HEADS, HEAD_CHANNELS, QUERY_COUNT)
        and attrs(transpose).get("perm") == [0, 2, 1]
        and graph.shape(transpose.output[0]) == (1, QUERY_COUNT, WIDTH),
        "unexpected attention weighting or reduction",
    )
    weight_view = mul.input[1] if mul.input[0] == concat.output[0] else mul.input[0]
    weight_reshape = graph.producer(weight_view, "Reshape")
    weight_transpose = graph.producer(weight_reshape.input[0], "Transpose")
    weights = weight_transpose.input[0]
    require(
        graph.shape(weight_view) == (HEADS, 1, QUERY_COUNT, total)
        and attrs(weight_transpose).get("perm") == [0, 2, 1, 3]
        and graph.shape(weights) == (1, QUERY_COUNT, HEADS, total),
        "unexpected attention weight layout",
    )
    values, grids, spans = set(), set(), []
    for level, (sample, (height, width)) in enumerate(zip(samples, LEVELS, strict=True)):
        policy = attrs(sample)
        require(
            policy.get("mode", b"bilinear") == b"bilinear"
            and policy.get("padding_mode", b"zeros") == b"zeros"
            and policy.get("align_corners", 0) == 0,
            "unexpected attention interpolation",
        )
        value_reshape = graph.producer(sample.input[0], "Reshape")
        value_slice = graph.producer(value_reshape.input[0], "Slice")
        flat = graph.producer(value_slice.input[0], "Reshape")
        value_transpose = graph.producer(flat.input[0], "Transpose")
        steps = graph.constants.get(value_slice.input[4]) if len(value_slice.input) > 4 else np.ones(1)
        require(
            graph.shape(sample.input[0]) == (HEADS, HEAD_CHANNELS, height, width)
            and graph.shape(value_slice.output[0]) == (HEADS, HEAD_CHANNELS, height * width)
            and len(value_slice.input) >= 4
            and graph.constants.get(value_slice.input[3]) is not None
            and graph.constants[value_slice.input[3]].tolist() in ([2], [-1])
            and steps is not None
            and steps.tolist() == [1]
            and graph.shape(flat.output[0]) == (HEADS, HEAD_CHANNELS, TOKENS)
            and attrs(value_transpose).get("perm") == [0, 2, 3, 1]
            and graph.shape(value_transpose.input[0]) == (1, TOKENS, HEADS, HEAD_CHANNELS),
            f"unexpected attention value layout at level {level}",
        )
        values.add(value_transpose.input[0])
        spans.append((_constant_scalar(graph, value_slice.input[1]), _constant_scalar(graph, value_slice.input[2])))
        split = graph.producer(sample.input[1], "Split")
        grid_reshape = graph.producer(split.input[0], "Reshape")
        grid_transpose = graph.producer(grid_reshape.input[0], "Transpose")
        require(
            list(split.output).index(sample.input[1]) == level
            and attrs(split).get("axis") in (-2, 2)
            and len(split.input) == 2
            and graph.constants.get(split.input[1]) is not None
            and graph.constants[split.input[1]].tolist() == list(POINTS)
            and graph.shape(grid_reshape.output[0]) == (HEADS, QUERY_COUNT, total, 2)
            and attrs(grid_transpose).get("perm") == [0, 2, 1, 3, 4]
            and graph.shape(grid_transpose.input[0]) == (1, QUERY_COUNT, HEADS, total, 2),
            f"unexpected attention grid layout at level {level}",
        )
        grids.add(grid_transpose.input[0])
    require(len(values) == 1 and len(grids) == 1, "levels sample different value or grid tensors")
    expected = [(sum(h * w for h, w in LEVELS[:i]), sum(h * w for h, w in LEVELS[: i + 1])) for i in range(len(LEVELS))]
    require(spans == expected, "levels do not partition the attention memory in order")
    return samples, transpose, values.pop(), grids.pop(), weights


def attention_constants(base):
    """Index each head, feature map and group of sampling points."""
    initializers = [int64(f"{base}/head_{head}", head) for head in range(HEADS)]
    initializers += [int64(f"{base}/axis_1", [1]), int64(f"{base}/axis_2", [2]), int64(f"{base}/last", [-1])]
    begin = 0
    for level, ((height, width), count) in enumerate(zip(LEVELS, POINTS, strict=True)):
        initializers += [
            int64(f"{base}/level_{level}/first_token", [begin]),
            int64(f"{base}/level_{level}/last_token", [begin + height * width]),
            int64(f"{base}/level_{level}/first_point", [sum(POINTS[:level])]),
            int64(f"{base}/level_{level}/last_point", [sum(POINTS[:level]) + count]),
            int64(f"{base}/level_{level}/shape", [1, HEAD_CHANNELS, height, width]),
        ]
        begin += height * width

    return initializers


def reference_logs(model, layers, epsilon, lower, upper):
    """Match each decoder layer's inverse sigmoid of its sigmoid reference, returning (Log node, logits) pairs.

    The first layer refines the decoder's input reference logits, and each later layer the previous layer's
    delta-plus-reference sum.
    """
    graph = index(model)
    logs = [n for n in model.graph.node if n.op_type == "Log"]
    require(len(logs) == layers, "expected one reference inverse-sigmoid Log per decoder layer")
    logits = [_inverse_sigmoid_input(graph, log, epsilon) for log in logs]
    require(logits[0] == "reference_logits", "the first layer must refine the decoder's input reference logits")
    for current in logits[1:]:
        node = graph.producers.get(current)
        require(node is not None and node.op_type == "Add", "expected delta + reference refinement")
    names = {name for n in model.graph.node for name in (*n.input, *n.output)} | set(graph.constants)
    require(lower not in names and upper not in names, "reference bound name collision")

    return list(zip(logs, logits, strict=True))


def _inverse_sigmoid_input(graph, log, epsilon):
    """The logits z of one upstream inverse_sigmoid(sigmoid(z)) chain that ends at this Log."""
    producers, constants = graph.producers, graph.constants
    division = producers.get(log.input[0])
    require(division is not None and division.op_type == "Div", "expected inverse-sigmoid ratio")
    clips = [producers.get(x) for x in division.input]
    require(all(n is not None and n.op_type == "Clip" for n in clips), "expected clamped ratio operands")
    for node in clips:
        require(
            len(node.input) >= 2
            and node.input[1] in constants
            and np.asarray(constants[node.input[1]]).size == 1
            and np.asarray(constants[node.input[1]]).item() == epsilon,
            "unexpected inverse-sigmoid epsilon",
        )
        if len(node.input) > 2 and node.input[2]:
            require(
                node.input[2] in constants and np.asarray(constants[node.input[2]]).item() == 1,
                "unexpected inverse-sigmoid upper bound",
            )
    sigmoid_clip = producers.get(clips[0].input[0])
    complement = producers.get(clips[1].input[0])
    require(sigmoid_clip is not None and sigmoid_clip.op_type == "Clip", "expected bounded sigmoid")
    require(
        complement is not None
        and complement.op_type == "Sub"
        and complement.input[1] == sigmoid_clip.output[0]
        and complement.input[0] in constants
        and np.asarray(constants[complement.input[0]]).item() == 1,
        "unexpected inverse-sigmoid complement",
    )
    require(
        len(sigmoid_clip.input) == 3
        and all(x in constants for x in sigmoid_clip.input[1:])
        and [np.asarray(constants[x]).item() for x in sigmoid_clip.input[1:]] == [0, 1],
        "unexpected sigmoid clamp",
    )
    sigmoid = producers.get(sigmoid_clip.input[0])
    require(sigmoid is not None and sigmoid.op_type == "Sigmoid", "Log is not a reference-logit chain")
    return sigmoid.input[0]


def anchor_logits(model, invalid_logit, replacement):
    """Match the backbone's input-independent anchor operand of its reference logits.

    Returns the Add node, the anchor tensor's name, its value, and a mask of the invalid anchors upstream marks with
    the float32 maximum.
    """
    graph = index(model)
    add = graph.producer("reference_logits", "Add")
    anchors = [x for x in add.input if "input" not in ancestors(x, graph.producers)]
    require(len(anchors) == 1, "expected one input-independent anchor operand")
    anchor = anchors[0]
    value = graph.constants.get(anchor)
    if value is None:
        value = ReferenceEvaluator(extract(model, [], [anchor])).run(None, {})[0]
    value = np.asarray(value, np.float32)
    invalid = value == np.finfo(np.float32).max
    require(
        value.shape == (1, TOKENS, 4)
        and invalid.any()
        and np.isfinite(value[~invalid]).all()
        and np.abs(value[~invalid]).max() < invalid_logit
        and (invalid.all(-1) | ~invalid.any(-1)).all(),
        "unexpected anchor logits",
    )
    require(replacement not in graph.values and replacement not in graph.constants, "anchor name collision")

    return add, anchor, value, invalid


def validate_decoder(decoder, layers):
    """Check the rewritten decoder samples batch-one head maps with the upstream interpolation."""
    values = index(decoder).values
    samples = [node for node in decoder.graph.node if node.op_type == "GridSample"]
    require(len(samples) == layers * HEADS * len(LEVELS), "expected one GridSample per layer, head and level")
    maps = {(1, HEAD_CHANNELS, height, width) for height, width in LEVELS}
    for node in samples:
        dimensions = shape(values[node.input[0]]) if node.input[0] in values else None
        require(dimensions in maps, "unexpected attention geometry")
        policy = attrs(node)
        require(
            policy.get("mode", b"bilinear") == b"bilinear"
            and policy.get("padding_mode", b"zeros") == b"zeros"
            and policy.get("align_corners", 0) == 0,
            "unexpected attention interpolation",
        )
