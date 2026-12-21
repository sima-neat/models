"""Split RF-DETR Medium at proposal selection and adapt both components for the MLA.

convert.py calls prepare_model and checks the split graphs against the export. compile.py, quantize.py, the FP32
baseline and the build tests read the component interface constants, so the module loads without ONNX Runtime or
onnxsim.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
from utils import surgery_helpers as graph

MODEL_ID = "rf_detr_medium"
IMAGE_SIZE = 576
# The backbone emits one feature-map cell per 16x16 patch, and the encoder scores one proposal per cell.
FEATURE_SIZE = IMAGE_SIZE // 16
PROPOSAL_COUNT = FEATURE_SIZE * FEATURE_SIZE
QUERY_COUNT = 300
CLASS_COUNT = 91
BACKBONE_BLOCKS = 12
WINDOW_BLOCKS = 9
GLOBAL_ATTENTION_BLOCKS = BACKBONE_BLOCKS - WINDOW_BLOCKS
DECODER_LAYERS = 4

INPUT = "input"
FEATURES = "backbone_features"
SCORES = "proposal_scores"
BOXES = "proposal_boxes"
PROPOSALS = "proposals"
INPUT_SHAPE = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
OUTPUT_SHAPES = {"dets": [1, QUERY_COUNT, 4], "labels": [1, QUERY_COUNT, CLASS_COUNT]}
OUTPUTS = list(OUTPUT_SHAPES)

BOUNDARY_SHAPES = {
    FEATURES: [1, 256, FEATURE_SIZE, FEATURE_SIZE],
    SCORES: [1, PROPOSAL_COUNT],
    BOXES: [1, PROPOSAL_COUNT, 4],
    PROPOSALS: [1, QUERY_COUNT, 4],
}


def prepare_model(source: Path, output_dir: Path) -> tuple[Path, Path]:
    """Write the two component graphs: the backbone up to the proposals, and the decoder after their selection."""
    output_dir.mkdir(parents=True, exist_ok=True)
    backbone_path, decoder_path = (output_dir / f"{MODEL_ID}_{part}.onnx" for part in ("backbone", "decoder"))

    full = onnx.load(source)
    onnx.checker.check_model(full)
    graph.validate_interface(full, {INPUT: INPUT_SHAPE}, OUTPUT_SHAPES)
    graph.require_folded(full)

    full = remove_noop_masks(full, {"Where": 6, "ScatterND": 1})
    full = remove_identities(full, {"Cast": 4, "Expand": 2, "Gather": 2})
    backbone, decoder = split_model(full, backbone_path, decoder_path)

    backbone = optimize_window_attention(backbone, WINDOW_BLOCKS)
    backbone = fold_backbone_score_scale(backbone, BACKBONE_BLOCKS)
    backbone = fold_gelu_constants(backbone, BACKBONE_BLOCKS)

    decoder = simplify_decoder(decoder)
    # onnxsim turns the singleton feature-level axis of the reference points into a Gather.
    decoder = remove_identities(decoder, {"Gather": 1})
    decoder = optimize_decoder_attention(decoder, DECODER_LAYERS)
    decoder = merge_query_sine_embedding(decoder)

    for component, path in ((backbone, backbone_path), (decoder, decoder_path)):
        component.ir_version = 8
        onnx.checker.check_model(component)
        onnx.save(component, path)

    return backbone_path, decoder_path


def split_model(
    model: onnx.ModelProto, backbone_path: Path, decoder_path: Path
) -> tuple[onnx.ModelProto, onnx.ModelProto]:
    """Split around the CPU step that selects the top proposals.

    The backbone returns the feature map and every proposal's score and box. The decoder reads that feature map and
    the selected boxes.
    """
    cuts = graph.proposal_boundary(model, *BOUNDARY_SHAPES.values())
    for value, name in zip(cuts, BOUNDARY_SHAPES, strict=True):
        graph.rename_value(model, value, name)
    for name, shape in BOUNDARY_SHAPES.items():
        graph.set_value_info(model, name, shape)

    model = onnx.shape_inference.infer_shapes(model)
    graph.validate_interface(model, {INPUT: INPUT_SHAPE}, OUTPUT_SHAPES)
    model.ir_version = 8
    onnx.checker.check_model(model)

    full_path = backbone_path.with_name(f"{MODEL_ID}_full.onnx")
    onnx.save(model, full_path)
    onnx.utils.extract_model(str(full_path), str(backbone_path), [INPUT], [FEATURES, SCORES, BOXES])
    onnx.utils.extract_model(str(full_path), str(decoder_path), [FEATURES, PROPOSALS], OUTPUTS)

    return onnx.load(backbone_path), onnx.load(decoder_path)


def remove_noop_masks(model: onnx.ModelProto, expected_counts: dict[str, int]) -> onnx.ModelProto:
    """Where(all-False constant, X, Y) is Y, and a ScatterND that overwrites every row is its updates."""
    return graph.bypass(model, graph.noop_mask_source, expected_counts, "no-op masks")


def remove_identities(model: onnx.ModelProto, expected_counts: dict[str, int]) -> onnx.ModelProto:
    """Bypass same-type Casts, same-shape Expands, and Gathers that read one slice of a singleton stack.

    The decoder stacks every layer's final LayerNorm for auxiliary losses and keeps only the last one, so bypassing
    that Gather also removes the LayerNorms whose results are never used.
    """
    return graph.bypass(model, graph.identity_source, expected_counts, "identities")


def optimize_window_attention(model: onnx.ModelProto, blocks: int) -> onnx.ModelProto:
    """Commute identical window/head permutations through unmasked attention."""
    model = onnx.shape_inference.infer_shapes(model)
    for q, k, v, output in graph.window_attention_blocks(model, blocks):
        graph.replace_permutation(q, [0, 2, 1, 3], [2, 0, 1, 3])
        graph.replace_permutation(k, [0, 2, 3, 1], [2, 0, 3, 1])
        graph.replace_permutation(v, [0, 2, 1, 3], [2, 0, 1, 3])
        graph.replace_permutation(output, [0, 2, 1, 3], [1, 2, 0, 3])

    return graph.prune(model)


def fold_backbone_score_scale(model: onnx.ModelProto, blocks: int) -> onnx.ModelProto:
    """Scale the Q projection instead of every [windows, heads, tokens, tokens] attention score."""
    for softmax, scores, scale, parameters in graph.query_projections(model, blocks):
        # A power of two changes only float exponents, so the folded graph is exact.
        graph.require(scale > 0 and math.frexp(scale)[0] == 0.5, f"power-of-two scale at {softmax.name}")
        graph.scale_initializers(model, parameters, np.float32(scale))
        softmax.input[0] = scores.output[0]

    return graph.prune(model)


def fold_gelu_constants(model: onnx.ModelProto, blocks: int) -> onnx.ModelProto:
    """Compute fc2(z (1 + erf(z))) / sqrt(2) with z = fc1(x) / sqrt(2), the same exact GELU.

    The exporter's 0.5 h (1 + erf(h / sqrt(2))) spends a Div and a Mul on every [tokens, 1536] hidden activation.
    Folding both constants into the fc1 and fc2 weights leaves Erf, Add, Mul.
    """
    scale = np.float32(1 / math.sqrt(2))
    for erf, hidden, gate, fc2, parameters in graph.gelu_blocks(model, blocks):
        graph.scale_initializers(model, parameters, scale)
        erf.input[0] = hidden
        fc2.input[0] = gate.output[0]

    return graph.prune(model)


def simplify_decoder(decoder: onnx.ModelProto) -> onnx.ModelProto:
    """Fold what the fixed boundary shapes make constant in the extracted decoder."""
    from onnxsim import simplify

    decoder, valid = simplify(
        decoder,
        overwrite_input_shapes={name: BOUNDARY_SHAPES[name] for name in (FEATURES, PROPOSALS)},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("RF-DETR decoder simplification failed validation")

    return decoder


def optimize_decoder_attention(model: onnx.ModelProto, layers: int) -> onnx.ModelProto:
    """Keep self-attention, head merge and projection in NCHW; leave deformable attention alone."""
    model = onnx.shape_inference.infer_shapes(model)
    index = graph.index_graph(model)
    replacements, replaced_outputs = {}, set()
    for attention in graph.self_attention_blocks(model, index, layers):
        nodes, initializers = channels_first_attention(index, attention)
        model.graph.initializer.extend(initializers)
        # Insert at the original output, after all Q/K/V and bias producers.
        replacements[attention.output] = nodes
        replaced_outputs.update(node.output[0] for node in attention.nodes)

    graph.replace_nodes(model, replacements, replaced_outputs)

    return graph.prune(model)


def channels_first_attention(
    index: graph.GraphIndex, attention: graph.SelfAttention
) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto]]:
    """Build one self-attention with Einsum over [1, channels, heads, tokens], and its projection as a 1x1 Conv."""
    prefix = attention.name + "/nchw/"
    graph.require_unused_names(index, prefix)
    heads, tokens, channels = attention.heads, attention.tokens, attention.channels
    nodes, initializers = [], []

    def node(kind, inputs, name, outputs=None, **attributes):
        outputs = outputs or [prefix + name]
        nodes.append(helper.make_node(kind, inputs, outputs, name=prefix + name, **attributes))

        return outputs[0]

    def constant(name, value):
        initializers.append(numpy_helper.from_array(np.asarray(value), prefix + name))

        return prefix + name

    def channels_first(value, name, permutation):
        """Return value as [1, D, H, T], folding the exporter's head Transpose into the permutation."""
        if value in index.constants:  # Layer 0 V comes from the learned queries and is already folded.
            graph.require(len(index.users[value]) == 1, f"shared constant {value}")
            return constant(name, np.ascontiguousarray(index.constants[value].transpose(permutation)))

        source = index.producers[value]
        if source.op_type == "Transpose" and len(index.users[value]) == 1:
            exported = graph.attributes(source)["perm"]
            return node("Transpose", [source.input[0]], name, perm=[exported[axis] for axis in permutation])

        return node("Transpose", [value], name, perm=permutation)

    # Q and V are [1, H, T, D], and K is [1, H, D, T].
    q = channels_first(attention.q, "q", [0, 3, 1, 2])
    k = channels_first(attention.k, "k", [0, 2, 1, 3])
    v = channels_first(attention.v, "v", [0, 3, 1, 2])
    scores = node("Einsum", [q, k], "scores", equation="nchw,nchq->nqhw")
    scaled = node("Mul", [scores, attention.factor], "scaled")
    probabilities = node("Softmax", [scaled], "probabilities", axis=1)
    values = node("Einsum", [probabilities, v], "values", equation="nchw,nqhc->nqhw")

    split = [prefix + f"head{head}" for head in range(heads)]
    node("Split", [values, constant("split_sizes", np.ones(heads, dtype=np.int64))], "split", outputs=split, axis=2)
    packed = node("Concat", split, "packed", axis=1)

    # Gemm or MatMul computes X @ W + b with W stored [in, out]. A 1x1 Conv needs [out, in, 1, 1].
    weight = index.constants[attention.weight].T.reshape(channels, heads * attention.head_channels, 1, 1)
    weights = constant("weight", np.ascontiguousarray(weight))
    projected = node("Conv", [packed, weights, attention.bias], "projection", kernel_shape=[1, 1])
    sequence = node("Transpose", [projected], "sequence", perm=[0, 3, 2, 1])
    output_shape = constant("output_shape", np.array([1, tokens, channels], dtype=np.int64))
    node("Reshape", [sequence, output_shape], "output", outputs=[attention.output])

    return nodes, initializers


def merge_query_sine_embedding(model: onnx.ModelProto) -> onnx.ModelProto:
    """Compute the interleaved sine/cosine query embedding as one Sin over all 512 angles.

    Each coordinate's 128 columns alternate sin(c s / t_2i) and cos(c s / t_2i+1). With cos(a) = sin(a + pi / 2),
    every column is sin(c_k f + phase), so one MatMul from the four coordinates, a phase Add and a Sin produce the
    same columns without the slice/interleave chain.
    """
    model = onnx.shape_inference.infer_shapes(model)
    index = graph.index_graph(model)
    embedding, coordinates, blocks = graph.query_sine_embedding(model, index)

    width = len(blocks[0][2])
    frequency = np.zeros((4, 4 * width), dtype=np.float64)
    phase = np.zeros(4 * width, dtype=np.float32)
    for block, (coordinate, scale, temperatures) in enumerate(blocks):
        columns = slice(block * width, (block + 1) * width)
        frequency[coordinate, columns] = scale / temperatures.astype(np.float64)
        phase[columns][1::2] = np.float32(math.pi / 2)

    prefix = embedding.name + "/sine/"
    graph.require_unused_names(index, prefix)
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(frequency.astype(np.float32), prefix + "frequency"),
            numpy_helper.from_array(phase, prefix + "phase"),
        ]
    )
    nodes = [
        helper.make_node("MatMul", [coordinates, prefix + "frequency"], [prefix + "angles"], name=prefix + "angles"),
        helper.make_node("Add", [prefix + "angles", prefix + "phase"], [prefix + "shifted"], name=prefix + "shifted"),
        helper.make_node("Sin", [prefix + "shifted"], list(embedding.output), name=prefix + "embedding"),
    ]
    output = embedding.output[0]
    graph.replace_nodes(model, {output: nodes}, {output})

    return graph.prune(model)
