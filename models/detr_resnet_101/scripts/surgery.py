"""Rewrite the converted DETR ResNet-101 graph into equivalent forms the MLA compiles efficiently.

Three exact rewrites run on the folded export, each guarded by the number of matches it expects:

- every frozen batch norm (a Mul and an Add by per-channel constants) folds into the convolution before it;
- every attention mask, which is all zeros for an unpadded input, is dropped from its scores;
- every attention block keeps its scores, softmax and output projection in an NCHW layout: Q, K and V become
  [1, D, H, T], the scores an einsum over D, the softmax runs over the key axis as channels, and the output
  projection becomes a 1x1 convolution on the head-packed values.

The graph then ends the box head before its final Sigmoid, so the package returns box logits for Neat's DETR
box decoder, which applies that sigmoid itself.

convert.py calls prepare_model and checks the rewritten graph. compile.py, calibration.py and baseline_accuracy.py read
the interface constants. utils/surgery_helpers.py holds the graph lookups, which quantize.py uses too.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
from utils import surgery_helpers as graph

# A square 640x640 input runs about three times as fast as a stretched 1280x720 input and scores about as well
# in FP32 on COCO val2017. Images of any shape are stretched to it.
INPUT_HEIGHT, INPUT_WIDTH = 640, 640
QUERY_COUNT = 100
# 91 COCO category slots plus the "no object" class.
CLASS_COUNT = 92
# The ResNet-101 backbone's 104 convolutions each carry a frozen batch norm.
BATCH_NORMS = 104
ENCODER_LAYERS = 6
DECODER_LAYERS = 6
# The six encoder self-attentions and six decoder cross-attentions read a padding mask.
MASKED_ATTENTIONS = ENCODER_LAYERS + DECODER_LAYERS
# onnxsim folds the first decoder self-attention, whose input is all zeros, into a constant.
ATTENTIONS = ENCODER_LAYERS + 2 * DECODER_LAYERS - 1

INPUT = "input"
INPUT_SHAPE = [1, 3, INPUT_HEIGHT, INPUT_WIDTH]
SOURCE_OUTPUT_SHAPES = {"logits": [1, QUERY_COUNT, CLASS_COUNT], "pred_boxes": [1, QUERY_COUNT, 4]}
SOURCE_OUTPUTS = list(SOURCE_OUTPUT_SHAPES)
OUTPUT_SHAPES = {"logits": [1, QUERY_COUNT, CLASS_COUNT], "box_logits": [1, QUERY_COUNT, 4]}
OUTPUTS = list(OUTPUT_SHAPES)


def prepare_model(source: Path, output_dir: Path) -> Path:
    """Rewrite the folded export for the MLA, end it at the box logits, and return the path written."""
    output_dir.mkdir(parents=True, exist_ok=True)

    model = onnx.load(source)
    onnx.checker.check_model(model)
    graph.validate_interface(model, {INPUT: INPUT_SHAPE}, SOURCE_OUTPUT_SHAPES)
    graph.require_folded(model)

    model = fold_frozen_batch_norms(model, BATCH_NORMS)
    model = remove_zero_masks(model, MASKED_ATTENTIONS)
    model = optimize_attention(model, ATTENTIONS)
    model = cut_box_sigmoid(model)
    graph.validate_interface(model, {INPUT: INPUT_SHAPE}, OUTPUT_SHAPES)

    path = output_dir / "detr_resnet_101_nchw_attention.onnx"
    onnx.save(model, path)

    return path


def fold_frozen_batch_norms(model: onnx.ModelProto, expected: int) -> onnx.ModelProto:
    """Conv(x, W, b) * s + t is Conv(x, W * s, b * s + t) for per-output-channel constants s and t."""
    lookup = graph.index(model)
    folded = 0
    for conv in list(model.graph.node):
        if conv.op_type != "Conv":
            continue

        readers = lookup.users[conv.output[0]]
        if len(readers) != 1 or readers[0] is None or readers[0].op_type != "Mul":
            continue

        scale_node = readers[0]
        shift_node = graph.sole_reader(lookup, scale_node, "Add")
        _, scale_name = graph.constant_operand(lookup, scale_node)
        _, shift_name = graph.constant_operand(lookup, shift_node)

        weight = lookup.constants[conv.input[1]]
        channels = weight.shape[0]
        scale, shift = lookup.constants[scale_name], lookup.constants[shift_name]
        graph.require(scale.shape == shift.shape == (1, channels, 1, 1), f"per-channel batch norm after {conv.name}")

        bias = lookup.constants[conv.input[2]] if len(conv.input) > 2 else np.zeros(channels, np.float32)
        prefix = conv.name + "/folded_batch_norm/"
        weight_name, bias_name = prefix + "weight", prefix + "bias"
        model.graph.initializer.extend(
            [
                numpy_helper.from_array((weight * scale.reshape(channels, 1, 1, 1)).astype(np.float32), weight_name),
                numpy_helper.from_array((bias * scale.ravel() + shift.ravel()).astype(np.float32), bias_name),
            ]
        )

        del conv.input[1:]
        conv.input.extend([weight_name, bias_name])
        graph.replace_uses(model, shift_node.output[0], conv.output[0])
        folded += 1

    graph.require(folded == expected, f"expected {expected} frozen batch norms, found {folded}")

    return graph.prune_and_check(model)


def remove_zero_masks(model: onnx.ModelProto, expected: int) -> onnx.ModelProto:
    """Adding an all-zero mask to the attention scores changes nothing, so the softmax reads the scores directly."""
    lookup = graph.index(model)
    removed = 0
    for node in list(model.graph.node):
        if node.op_type != "Add" or not any(
            reader and reader.op_type == "Softmax" for reader in lookup.users[node.output[0]]
        ):
            continue

        scores, mask = graph.constant_operand(lookup, node)
        graph.require(not lookup.constants[mask].any(), f"mask at {node.name} excludes positions")
        graph.require(
            lookup.shapes.get(scores) == lookup.shapes.get(node.output[0]), f"broadcasting mask at {node.name}"
        )

        graph.replace_uses(model, node.output[0], scores)
        removed += 1

    graph.require(removed == expected, f"expected {expected} attention masks, found {removed}")

    return graph.prune_and_check(model)


def optimize_attention(model: onnx.ModelProto, expected: int) -> onnx.ModelProto:
    """Keep each attention's scores, softmax, head merge and output projection in NCHW."""
    lookup = graph.index(model)
    replacements, removed = {}, set()
    for softmax in [node for node in model.graph.node if node.op_type == "Softmax"]:
        attention = graph.match_attention(lookup, softmax)
        replacements[attention.output] = nchw_attention(model, lookup, attention, softmax.name + "/nchw/")
        removed.update(node.output[0] for node in attention.nodes)

    graph.require(len(replacements) == expected, f"expected {expected} attention blocks, found {len(replacements)}")

    graph.splice(model, replacements, removed)

    return graph.prune_and_check(model)


def nchw_attention(
    model: onnx.ModelProto, lookup: graph.GraphIndex, attention: graph.Attention, prefix: str
) -> list[onnx.NodeProto]:
    """Return the nodes that compute the attention in NCHW, and add their constants to the model."""
    heads, queries, dim = attention.heads, attention.queries, attention.dim
    nodes = []

    def node(kind, inputs, name, outputs=None, **attributes):
        outputs = outputs or [prefix + name]
        nodes.append(helper.make_node(kind, inputs, outputs, name=prefix + name, **attributes))

        return outputs[0]

    def constant(name, value):
        model.graph.initializer.append(numpy_helper.from_array(np.asarray(value), prefix + name))
        return prefix + name

    def channels_first(value, name):
        # [1,H,T,D] (Q, V) or [1,H,D,T] (K) -> [1,D,H,T], folding the exporter's head Transpose into it.
        target = [0, 2, 1, 3] if value == attention.k else [0, 3, 1, 2]
        if value in lookup.constants:  # The first cross-attention's queries come from the folded first layer.
            graph.require(len(lookup.users[value]) == 1, f"shared constant {value}")
            return constant(name, np.ascontiguousarray(lookup.constants[value].transpose(target)))

        source = lookup.producers[value]
        if source.op_type == "Transpose" and len(lookup.users[value]) == 1:
            perm = graph.attributes(source)["perm"]
            return node("Transpose", [source.input[0]], name, perm=[perm[axis] for axis in target])

        return node("Transpose", [value], name, perm=target)

    q4, k4, v4 = channels_first(attention.q, "q"), channels_first(attention.k, "k"), channels_first(attention.v, "v")
    # Scores [1, keys, H, queries]: the softmax then reduces over the key axis held as channels.
    scores = node("Einsum", [q4, k4], "scores", equation="nchw,nchq->nqhw")
    scaled = node("Mul", [scores, attention.factor], "scaled")
    probabilities = node("Softmax", [scaled], "probabilities", axis=1)
    values = node("Einsum", [probabilities, v4], "values", equation="nchw,nqhc->nqhw")

    split = [prefix + f"head{index}" for index in range(heads)]
    node("Split", [values, constant("split_sizes", np.ones(heads, dtype=np.int64))], "split", outputs=split, axis=2)
    packed = node("Concat", split, "packed", axis=1)

    # MatMul computes X @ W + b with W stored [in, out]. A 1x1 Conv needs [out, in, 1, 1].
    channels = attention.weight.shape[1]
    conv_weight = constant("weight", np.ascontiguousarray(attention.weight.T.reshape(channels, heads * dim, 1, 1)))
    projected = node("Conv", [packed, conv_weight, attention.bias], "projection", kernel_shape=[1, 1])
    sequence = node("Transpose", [projected], "sequence", perm=[0, 3, 2, 1])
    node(
        "Reshape",
        [sequence, constant("output_shape", np.array([1, queries, channels], dtype=np.int64))],
        "output",
        outputs=[attention.output],
    )

    return nodes


def cut_box_sigmoid(model: onnx.ModelProto) -> onnx.ModelProto:
    """End the box head at the logits its final Sigmoid reads, and publish them as box_logits."""
    lookup = graph.index(model)
    sigmoid = graph.producer(lookup, "pred_boxes", "Sigmoid")
    logits = sigmoid.input[0]
    graph.require(lookup.users[logits] == [sigmoid], f"box logits read outside {sigmoid.name}")

    head = lookup.producers[logits]
    head.output[list(head.output).index(logits)] = "box_logits"
    model.graph.node.remove(sigmoid)
    next(value for value in model.graph.output if value.name == "pred_boxes").name = "box_logits"

    return graph.prune_and_check(model)
