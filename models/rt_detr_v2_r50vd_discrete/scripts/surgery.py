"""Split the validated static RT-DETRv2 R50vd discrete-sampling export at its CPU proposal-selection boundary.

Shape freezing and the proposal split preserve numerical operations. The backbone then gets
finite invalid anchors. The decoder's discrete sampling becomes nearest-neighbour GridSample,
which picks the same pixels except at exact rounding ties, then gets per-head attention
sampling, which reorders no arithmetic, and the bounded reference logits below, a measured
approximation that compile.py checks against the original floating model.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

MODEL_ID = "rt_detr_v2_r50vd_discrete"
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
DECODER_LAYERS = 6
# How the rewritten decoder samples: upstream's discrete sampling rounds each location to the
# nearest pixel and clamps it to the map, which GridSample states as nearest with border padding.
SAMPLING = {"mode": b"nearest", "padding_mode": b"border", "align_corners": 0}
# Random sampling locations, including some outside the image, on which each discrete level must
# pick the same pixels as its GridSample replacement; only exact rounding ties may differ.
CHECK_SEED = 400
MAX_TIE_FRACTION = 1e-4
# Upstream marks anchors outside (0.01, 0.99) with float32's maximum, which BF16 cannot hold.
# Any logit this large reaches the decoder as the same reference: sigmoid gives 1 exactly in
# float32, and the decoder's bounded reference logits clip it to their upper bound.
INVALID_ANCHOR_LOGIT = 1e4
INPUT_SHAPE = (1, 3, IMAGE_SIZE, IMAGE_SIZE)
BACKBONE_OUTPUTS = {
    "attention_memory": (1, TOKENS, WIDTH),
    "query_content": (1, TOKENS, WIDTH),
    "proposal_scores": (1, TOKENS),
    "reference_logits": (1, TOKENS, 4),
}
DECODER_INPUTS = {
    "attention_memory": (1, TOKENS, WIDTH),
    "query_content": (1, QUERY_COUNT, WIDTH),
    "reference_logits": (1, QUERY_COUNT, 4),
}
OUTPUTS = {"pred_boxes": (1, QUERY_COUNT, 4), "pred_logits": (1, QUERY_COUNT, CLASSES)}
INDEX_ROUTING = {"Identity", "Unsqueeze", "Reshape", "Expand", "Tile"}


def require(condition, message):
    if not condition:
        raise ValueError(f"Unsupported RT-DETRv2 graph: {message}")


def attrs(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def shape(value):
    dims = value.type.tensor_type.shape.dim
    return tuple(d.dim_value for d in dims) if all(d.HasField("dim_value") for d in dims) else None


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

    def producer(self, name, op_type):
        node = self.producers.get(name)
        require(node is not None and node.op_type == op_type, f"expected {op_type} producing {name}")
        return node

    def sole_user(self, node, op_type):
        readers = self.users.get(node.output[0], [])
        require(len(readers) == 1 and readers[0].op_type == op_type, f"expected {node.name} -> one {op_type}")
        return readers[0]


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

    onnx 1.17's Extractor inferred shapes itself; later releases keep only the value_info
    already present, so the rewrites below would see no intermediate shapes.
    """
    return onnx.utils.Extractor(onnx.shape_inference.infer_shapes(model)).extract_model(inputs, outputs)


def validate_source(model):
    metadata = {p.key: p.value for p in model.metadata_props}
    require(metadata.get("model_id") == MODEL_ID, "model identity mismatch")
    require(
        metadata.get("box_format") == "normalized_cxcywh" and metadata.get("class_output") == "logits",
        "unexpected public output semantics",
    )
    opset = onnx_opset_version()
    require([(x.domain, x.version) for x in model.opset_import] == [("", opset)], f"expected ONNX opset {opset}")
    require(
        {x.name: shape(x) for x in model.graph.input} == {"input": INPUT_SHAPE},
        "expected static batch-one 640 RGB input",
    )
    require(
        [(x.name, shape(x)) for x in model.graph.output] == list(OUTPUTS.items()),
        "unexpected public output shapes/order",
    )
    require(
        all(x.type.tensor_type.elem_type == TensorProto.FLOAT for x in (*model.graph.input, *model.graph.output)),
        "expected float32 public I/O",
    )
    onnx.checker.check_model(model)


def infer_and_freeze_shapes(model):
    """Use existing symbolic inference without merging/guessing unknown dimensions."""
    source = deepcopy(model)
    operations = [x.SerializeToString() for x in source.graph.node]
    weights = [x.SerializeToString() for x in source.graph.initializer]
    inferred = SymbolicShapeInference.infer_shapes(source, auto_merge=False, guess_output_rank=False)
    require(operations == [x.SerializeToString() for x in inferred.graph.node], "shape inference changed operations")
    require(weights == [x.SerializeToString() for x in inferred.graph.initializer], "shape inference changed weights")
    values = index(inferred).values
    frozen = []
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
        frozen.append(output)
    return inferred, frozen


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


def split_model(model):
    """Return backbone, decoder and evidence of the matched proposal contract."""
    validate_source(model)
    model, frozen = infer_and_freeze_shapes(model)
    graph = index(model)
    values, producers, constants = graph.values, graph.producers, graph.constants

    def matches(name, dimensions, dtype=TensorProto.FLOAT):
        return name in values and shape(values[name]) == dimensions and values[name].type.tensor_type.elem_type == dtype

    topks = [
        n
        for n in model.graph.node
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
        matches(scores, (1, TOKENS)) and matches(indices, (1, QUERY_COUNT), TensorProto.INT64),
        "unexpected proposal count or Top300 index type",
    )
    gathers = [
        n for n in model.graph.node if n.op_type == "GatherElements" and follows_indices(n.input[1], indices, producers)
    ]
    require(len(gathers) == 2, "expected exactly two Top300 gathers")
    by_width = {}
    for node in gathers:
        require(attrs(node).get("axis", 0) == 1, "unexpected proposal gather axis")
        dimensions = graph.shape(node.input[0])
        require(dimensions in ((1, TOKENS, WIDTH), (1, TOKENS, 4)), "unexpected gathered tensor shape")
        size = dimensions[-1]
        require(size not in by_width and matches(node.output[0], (1, QUERY_COUNT, size)), "ambiguous gathered content")
        require(matches(node.input[1], (1, QUERY_COUNT, size), TensorProto.INT64), "unexpected gather index layout")
        by_width[size] = node
    content, references = by_width[WIDTH], by_width[4]
    scorer = producers.get(scores)
    require(
        scorer is not None
        and scorer.op_type == "ReduceMax"
        and attrs(scorer).get("axes") in ([-1], [2])
        and attrs(scorer).get("keepdims", 1) == 0
        and matches(scorer.input[0], (1, TOKENS, CLASSES)),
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
        for n in model.graph.node
        if n.op_type == "Concat"
        and attrs(n).get("axis") == 1
        and matches(n.output[0], (1, TOKENS, WIDTH))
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

    # Prove the permitted routing copies each selected index across its last axis.
    # Shape freezing removes all model-data dependencies from this tiny integer graph.
    index_graph = extract(model, [indices], [n.input[1] for n in gathers])
    require([x.name for x in index_graph.graph.input] == [indices], "index expansion depends on model data")
    expected_indices = np.arange(QUERY_COUNT, dtype=np.int64)[None]
    expanded = ReferenceEvaluator(index_graph).run(None, {indices: expected_indices})
    for node, actual in zip(gathers, expanded, strict=True):
        expected = np.broadcast_to(expected_indices[..., None], (1, QUERY_COUNT, graph.shape(node.input[0])[-1]))
        require(np.array_equal(actual, expected), "index routing changes proposal order or values")

    backbone_outputs = [memory, content.input[0], scores, references.input[0]]
    decoder_inputs = [memory, content.output[0], references.output[0]]
    needed = set().union(*(ancestors(name, producers, decoder_inputs) for name in OUTPUTS))
    require("input" not in needed, "decoder retains a backbone dependency")
    backbone = extract(model, ["input"], backbone_outputs)
    decoder = extract(model, decoder_inputs, list(OUTPUTS))
    require(all(name in needed for name in decoder_inputs), "unused decoder boundary")
    require(not any(n.op_type == "GatherElements" for n in decoder.graph.node), "unresolved dynamic gather")
    require(not any(n.op_type == "TopK" for n in backbone.graph.node), "proposal selection remained in backbone")
    rename(backbone, dict(zip(backbone_outputs, BACKBONE_OUTPUTS, strict=True)))
    rename(decoder, dict(zip(decoder_inputs, DECODER_INPUTS, strict=True)))
    for component in (backbone, decoder):
        onnx.checker.check_model(component, full_check=True)
    return (
        backbone,
        decoder,
        {
            "model_id": MODEL_ID,
            "tokens": TOKENS,
            "width": WIDTH,
            "frozen_shapes": frozen,
            "source_boundaries": backbone_outputs,
            "source_indices": indices,
        },
    )


def _constant_scalar(graph, name):
    """The value of a scalar the frozen graph computes from constants alone."""
    if name in graph.constants:
        value = graph.constants[name]
    else:
        value = ReferenceEvaluator(extract(graph.model, [], [name])).run(None, {})[0]
    require(np.asarray(value).size == 1, f"expected a scalar constant: {name}")
    return int(np.asarray(value).reshape(()))


def _int64(name, values):
    return numpy_helper.from_array(np.asarray(values, np.int64), name)


def _splice(model, old, new_nodes, initializers):
    """Replace the node producing a tensor with new nodes that produce the same name."""
    nodes = list(model.graph.node)
    position = [node.name for node in nodes].index(old.name)
    nodes[position].output[0] = old.output[0] + "/upstream"
    del model.graph.node[:]
    model.graph.node.extend(nodes[:position] + new_nodes + nodes[position:])
    model.graph.initializer.extend(initializers)


def _prune(model):
    """Drop what no longer reaches an output; keep the public inputs and outputs."""
    model = extract(model, [v.name for v in model.graph.input], [v.name for v in model.graph.output])
    onnx.checker.check_model(model, full_check=True)
    return model


def samples_as_upstream(policy):
    return {
        key: policy.get(key, default)
        for key, default in (("mode", b"bilinear"), ("padding_mode", b"zeros"), ("align_corners", 0))
    } == SAMPLING


def _discrete_level(graph, output, maps, splits):
    """Match one discrete level: the value map and grid split its gathered output reads."""
    reached = ancestors(output, graph.producers, stops=set(maps) | set(splits))
    level_maps = [name for name in maps if name in reached]
    level_grids = [name for name in splits if name in reached]
    require(len(level_maps) == 1 and len(level_grids) == 1, "expected one value map and grid per discrete level")
    require(
        not {"input", "attention_memory", "query_content", "reference_logits"} & reached,
        "discrete level reads more than its value map and grid",
    )
    return level_maps[0], level_grids[0]


def _check_nearest(model, value_map, grid, output, width, rng):
    """Run one original discrete level and its nearest GridSample replacement on random locations."""
    import onnxruntime as ort

    original = extract(model, [value_map, grid], [output])
    heads, channels, height, _ = shape(index(original).values[value_map])
    points = shape(index(original).values[grid])[2]
    replacement = helper.make_model(
        helper.make_graph(
            [helper.make_node("GridSample", ["map", "grid"], ["sampled"], **SAMPLING)],
            "nearest",
            [
                helper.make_tensor_value_info("map", TensorProto.FLOAT, [heads, channels, height, width]),
                helper.make_tensor_value_info("grid", TensorProto.FLOAT, [heads, QUERY_COUNT, points, 2]),
            ],
            [helper.make_tensor_value_info("sampled", TensorProto.FLOAT, [heads, channels, QUERY_COUNT, points])],
        ),
        opset_imports=[helper.make_opsetid("", onnx_opset_version())],
        ir_version=original.ir_version,
    )
    pixels = rng.standard_normal((heads, channels, height, width)).astype(np.float32)
    locations = rng.uniform(-0.2, 1.2, (heads, QUERY_COUNT, points, 2)).astype(np.float32)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    (expected,) = ort.InferenceSession(original.SerializeToString(), options).run(
        None, {value_map: pixels, grid: locations}
    )
    (actual,) = ort.InferenceSession(replacement.SerializeToString(), options).run(
        None, {"map": pixels, "grid": 2 * locations + np.float32(1 / width - 1)}
    )
    differing = np.any(expected != actual, axis=1)
    require(expected.shape == actual.shape, "unexpected discrete level output shape")
    require(differing.mean() <= MAX_TIE_FRACTION, f"nearest GridSample picks other pixels: {differing.mean():.2e}")
    return float(differing.mean())


def nearest_sampling(model):
    """State each decoder layer's discrete sampling as nearest GridSample with border padding.

    Upstream rounds location * size + 0.5 down to a pixel index, clamps it to the map, and
    gathers that pixel, which the MLA cannot do with data-dependent indices. GridSample picks
    pixel round(((g + 1) * size - 1) / 2), so g = 2 * location - 1 + 1 / size selects the same
    pixel; border padding clamps it. Only exact rounding ties can differ, as the check shows.
    """
    model = deepcopy(model)
    graph = index(model)
    rng = np.random.default_rng(CHECK_SEED)
    maps = [
        node.output[0]
        for node in model.graph.node
        if node.op_type == "Reshape"
        and graph.shape(node.output[0]) in {(HEADS, HEAD_CHANNELS, h, w) for h, w in LEVELS}
    ]
    concats = [
        node
        for node in model.graph.node
        if node.op_type == "Concat"
        and attrs(node).get("axis") in (-1, 3)
        and [graph.shape(x) for x in node.input] == [(HEADS, HEAD_CHANNELS, QUERY_COUNT, p) for p in POINTS]
    ]
    require(len(concats) == DECODER_LAYERS, "expected one discrete sampling per decoder layer")
    require(not any(n.op_type == "GridSample" for n in model.graph.node), "expected discrete sampling only")
    splits = [
        name
        for node in model.graph.node
        if node.op_type == "Split"
        for name in node.output
        if graph.shape(name) in {(HEADS, QUERY_COUNT, p, 2) for p in POINTS}
    ]
    bias = np.concatenate([np.full((count, 2), 1 / width - 1, np.float32) for count, (_, width) in zip(POINTS, LEVELS)])
    ties, before = [], {}
    for concat in concats:
        sources = [_discrete_level(graph, output, maps, splits) for output in concat.input]
        split = graph.producers[sources[0][1]]
        require([grid for _, grid in sources] == list(split.output), "levels read different grid splits")
        require([graph.shape(m)[2:] for m, _ in sources] == list(LEVELS), "levels out of attention-memory order")
        for (value_map, grid), output, (_, width) in zip(sources, concat.input, LEVELS, strict=True):
            ties.append(_check_nearest(model, value_map, grid, output, width, rng))
        grid_reshape = graph.producer(split.input[0], "Reshape")
        grid_transpose = graph.producer(grid_reshape.input[0], "Transpose")
        locations = grid_transpose.input[0]
        require(
            attrs(grid_transpose).get("perm") == [0, 2, 1, 3, 4]
            and graph.shape(locations) == (1, QUERY_COUNT, HEADS, sum(POINTS), 2),
            "unexpected sampling location layout",
        )
        base = f"{concat.name}/nearest"
        model.graph.initializer.extend(
            [
                numpy_helper.from_array(np.array(2, np.float32), f"{base}/scale"),
                numpy_helper.from_array(bias.reshape(1, 1, 1, sum(POINTS), 2), f"{base}/bias"),
            ]
        )
        before[grid_transpose.name] = [
            helper.make_node("Mul", [locations, f"{base}/scale"], [f"{base}/scaled"], name=f"{base}/scaled"),
            helper.make_node("Add", [f"{base}/scaled", f"{base}/bias"], [f"{base}/grid"], name=f"{base}/grid"),
        ]
        grid_transpose.input[0] = f"{base}/grid"
        before[concat.name] = []
        for level, (value_map, grid) in enumerate(sources):
            name = f"{base}/level_{level}"
            before[concat.name].append(helper.make_node("GridSample", [value_map, grid], [name], name=name, **SAMPLING))
            concat.input[level] = name
    nodes = [new for node in model.graph.node for new in (*before.get(node.name, []), node)]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    logging.info(
        "Discrete levels as nearest GridSample: at most %.2e of sampled points differ (rounding ties)", max(ties)
    )
    return _prune(model)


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
        require(samples_as_upstream(policy), "unexpected attention interpolation")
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


def per_head_attention(model):
    """Sample each attention head on its own, as the compiler needs batch-one GridSample.

    Upstream folds the eight heads into the GridSample batch. Each head samples, weights
    and reduces its own channels, so separating the heads reorders no arithmetic.
    """
    model = deepcopy(model)
    graph = index(model)
    concats = {}
    for node in model.graph.node:
        if node.op_type == "GridSample":
            reader = graph.sole_user(node, "Concat")
            require(attrs(reader).get("axis") in (-1, 3), "expected the sampled levels concatenated last")
            concats[reader.name] = reader
    require(len(concats) == DECODER_LAYERS, f"expected {DECODER_LAYERS} deformable-attention samplings")
    for concat in concats.values():
        samples, transpose, value, grid, weights = _attention_levels(graph, concat)
        base = transpose.name
        initializers = [_int64(f"{base}/head_{head}", head) for head in range(HEADS)]
        initializers += [_int64(f"{base}/axis_1", [1]), _int64(f"{base}/axis_2", [2]), _int64(f"{base}/last", [-1])]
        begin = 0
        for level, ((height, width), count) in enumerate(zip(LEVELS, POINTS, strict=True)):
            initializers += [
                _int64(f"{base}/level_{level}/first_token", [begin]),
                _int64(f"{base}/level_{level}/last_token", [begin + height * width]),
                _int64(f"{base}/level_{level}/first_point", [sum(POINTS[:level])]),
                _int64(f"{base}/level_{level}/last_point", [sum(POINTS[:level]) + count]),
                _int64(f"{base}/level_{level}/shape", [1, HEAD_CHANNELS, height, width]),
            ]
            begin += height * width
        nodes, heads = [], []
        for head in range(HEADS):
            prefix = f"{base}/head_{head}"
            nodes += [
                helper.make_node("Gather", [value, prefix], [f"{prefix}/value"], name=f"{prefix}/value", axis=2),
                helper.make_node(
                    "Transpose", [f"{prefix}/value"], [f"{prefix}/channels"], name=f"{prefix}/channels", perm=[0, 2, 1]
                ),
                helper.make_node("Gather", [grid, prefix], [f"{prefix}/grid"], name=f"{prefix}/grid", axis=2),
                helper.make_node("Gather", [weights, prefix], [f"{prefix}/weights"], name=f"{prefix}/weights", axis=2),
                helper.make_node(
                    "Unsqueeze", [f"{prefix}/weights", f"{base}/axis_1"], [f"{prefix}/weight"], name=f"{prefix}/weight"
                ),
            ]
            sampled = []
            for level, sample in enumerate(samples):
                name = f"{prefix}/level_{level}"
                span = f"{base}/level_{level}"
                nodes += [
                    helper.make_node(
                        "Slice",
                        [f"{prefix}/channels", f"{span}/first_token", f"{span}/last_token", f"{base}/axis_2"],
                        [f"{name}/tokens"],
                        name=f"{name}/tokens",
                    ),
                    helper.make_node(
                        "Reshape", [f"{name}/tokens", f"{span}/shape"], [f"{name}/map"], name=f"{name}/map"
                    ),
                    helper.make_node(
                        "Slice",
                        [f"{prefix}/grid", f"{span}/first_point", f"{span}/last_point", f"{base}/axis_2"],
                        [f"{name}/grid"],
                        name=f"{name}/grid",
                    ),
                    helper.make_node(
                        "GridSample",
                        [f"{name}/map", f"{name}/grid"],
                        [f"{name}/sampled"],
                        name=f"{name}/sampled",
                        **attrs(sample),
                    ),
                ]
                sampled.append(f"{name}/sampled")
            nodes += [
                helper.make_node("Concat", sampled, [f"{prefix}/sampled"], name=f"{prefix}/sampled", axis=-1),
                helper.make_node(
                    "Mul", [f"{prefix}/sampled", f"{prefix}/weight"], [f"{prefix}/weighted"], name=f"{prefix}/weighted"
                ),
                helper.make_node(
                    "ReduceSum",
                    [f"{prefix}/weighted", f"{base}/last"],
                    [f"{prefix}/reduced"],
                    name=f"{prefix}/reduced",
                    keepdims=0,
                ),
                helper.make_node(
                    "Transpose", [f"{prefix}/reduced"], [f"{prefix}/output"], name=f"{prefix}/output", perm=[0, 2, 1]
                ),
            ]
            heads.append(f"{prefix}/output")
        nodes.append(helper.make_node("Concat", heads, [transpose.output[0]], name=f"{base}/heads", axis=-1))
        _splice(model, transpose, nodes, initializers)
    return _prune(model)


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


def bounded_reference_logits(model):
    """Replace each decoder layer's inverse_sigmoid(sigmoid(z)) chain, not arbitrary Log ops.

    Every layer refines its reference box as sigmoid(delta + inverse_sigmoid(reference)), and
    the reference is the previous layer's sigmoid, or the sigmoid of the decoder's input
    reference logits. AFE lowers Log to a calibrated INT8 lookup even under a BF16 policy, and
    its wide positive input range loses useful reference values. For each checked chain, clamp
    z to +/- -log(eps). FP32 sigmoid saturation makes this an approximation, not an
    algebraically exact floating-point cancellation.
    """
    model = deepcopy(model)
    graph = index(model)
    logs = [n for n in model.graph.node if n.op_type == "Log"]
    require(len(logs) == DECODER_LAYERS, "expected one reference inverse-sigmoid Log per decoder layer")
    epsilon = np.float32(1e-5)
    logits = [_inverse_sigmoid_input(graph, log, epsilon) for log in logs]
    require(logits[0] == "reference_logits", "the first layer must refine the decoder's input reference logits")
    for current in logits[1:]:
        node = graph.producers.get(current)
        require(node is not None and node.op_type == "Add", "expected delta + reference refinement")
    names = {name for n in model.graph.node for name in (*n.input, *n.output)} | set(graph.constants)
    lower, upper = "rt_detr_reference_logit_min", "rt_detr_reference_logit_max"
    require(lower not in names and upper not in names, "reference bound name collision")
    bound = np.float32(-np.log(epsilon))
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.array(-bound, np.float32), lower),
            numpy_helper.from_array(np.array(bound, np.float32), upper),
        ]
    )
    for layer, (log, value) in enumerate(zip(logs, logits, strict=True)):
        log.CopyFrom(
            helper.make_node("Clip", [value, lower, upper], list(log.output), name=f"bounded_reference_logits_{layer}")
        )
    # Prune only dead ancestors. Keep the exact public three-input/two-output ABI.
    return _prune(model)


def finite_invalid_anchors(model):
    """Replace the backbone's constant anchor computation with its value, keeping invalid anchors finite.

    After shape freezing, the anchors depend on no input. Evaluating them once is exact for
    every valid anchor; each invalid one, upstream's float32 maximum, becomes INVALID_ANCHOR_LOGIT.
    """
    model = deepcopy(model)
    graph = index(model)
    add = graph.producer("reference_logits", "Add")
    anchor_inputs = [x for x in add.input if "input" not in ancestors(x, graph.producers)]
    require(len(anchor_inputs) == 1, "expected one input-independent anchor operand")
    anchor = anchor_inputs[0]
    value = graph.constants.get(anchor)
    if value is None:
        value = ReferenceEvaluator(extract(model, [], [anchor])).run(None, {})[0]
    value = np.asarray(value, np.float32)
    invalid = value == np.finfo(np.float32).max
    require(
        value.shape == (1, TOKENS, 4)
        and invalid.any()
        and np.isfinite(value[~invalid]).all()
        and np.abs(value[~invalid]).max() < INVALID_ANCHOR_LOGIT
        and (invalid.all(-1) | ~invalid.any(-1)).all(),
        "unexpected anchor logits",
    )
    name = "rt_detr_finite_anchors"
    require(name not in graph.values and name not in graph.constants, "anchor name collision")
    model.graph.initializer.append(numpy_helper.from_array(np.where(invalid, INVALID_ANCHOR_LOGIT, value), name))
    add.input[list(add.input).index(anchor)] = name
    return _prune(model)


def validate_decoder(decoder):
    """Check the rewritten decoder samples batch-one head maps with the upstream interpolation."""
    values = index(decoder).values
    samples = [node for node in decoder.graph.node if node.op_type == "GridSample"]
    require(len(samples) == DECODER_LAYERS * HEADS * len(LEVELS), "expected one GridSample per layer, head and level")
    maps = {(1, HEAD_CHANNELS, height, width) for height, width in LEVELS}
    for node in samples:
        dimensions = shape(values[node.input[0]]) if node.input[0] in values else None
        require(dimensions in maps, "unexpected attention geometry")
        policy = attrs(node)
        require(samples_as_upstream(policy), "unexpected attention interpolation")


def prepare_model(source, destination):
    """Write the two component graphs: the split backbone and the rewritten decoder."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    backbone, decoder, _ = split_model(onnx.load(source))
    backbone = finite_invalid_anchors(backbone)
    decoder = nearest_sampling(decoder)
    decoder = per_head_attention(decoder)
    decoder = bounded_reference_logits(decoder)
    validate_decoder(decoder)
    paths = [destination / f"{name}.onnx" for name in ("backbone", "decoder")]
    for model, path in zip((backbone, decoder), paths, strict=True):
        onnx.save(model, path)
    return tuple(paths)
