"""Rebuild YOLOE-26-seg's text encoder and visual prompt encoder in the MLA's 4-D form and cut its detector at the
masked one-to-many heads and the mask prototypes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import finalize_graph, prune, rename_value, shapes
from onnx import helper, numpy_helper
from utils import surgery_helpers as graph

IMAGE_SIZE = 640
STRIDES = (8, 16, 32)
GRIDS = [IMAGE_SIZE // stride for stride in STRIDES]
EMBEDDING = 512
# MobileCLIP2-B's text context, and the detector's prompt slots: one class embedding each.
CONTEXT_TOKENS = 77
PROMPT_SLOTS = 80
MASK_COEFFICIENTS = 32
# The text transformer's blocks, attention heads and MLP width, and the hidden width of YOLOE's reprta.
TEXT_LAYERS, TEXT_HEADS, TEXT_HIDDEN, REPRTA_HIDDEN = 12, 8, 2048, 1024
# The class logit of a slot the prompt mask leaves out. A power of two, so BF16 holds it exactly, and its sigmoid is 0.
MASKED_LOGIT = -16384.0
# Bounds the 4-D graphs give what upstream leaves open: the causal mask's -inf, the attention score of a cell outside
# an example region (upstream's float32 minimum), and a normalization's maximum. A softmax gives either finite score a
# weight of 0, and BF16 holds both.
CAUSAL_MASK = -10000.0
REGION_MASK = -10000.0
BF16_MAX = 3.3895313892515355e38

# An example region is marked on the grid of the finest level, stride 8.
MASK_GRID = GRIDS[0]

# The graphs convert.py exports: Ultralytics' get_text_pe from token IDs; get_visual_pe from an image and the mask of
# one example region; and YOLOE's predict with the class embeddings as an input, which decodes the one-to-many branch
# into boxes, class scores and mask coefficients per anchor.
ANCHORS = sum(grid * grid for grid in GRIDS)
SOURCE_TEXT_INPUTS = {"token_ids": [1, CONTEXT_TOKENS]}
SOURCE_TEXT_OUTPUTS = {"class_embedding": [1, EMBEDDING]}
SOURCE_VISUAL_INPUTS = {"images": [1, 3, IMAGE_SIZE, IMAGE_SIZE], "region_mask": [1, 1, MASK_GRID, MASK_GRID]}
SOURCE_VISUAL_OUTPUTS = {"class_embedding": [1, 1, EMBEDDING]}
SOURCE_DETECTOR_INPUTS = {"images": [1, 3, IMAGE_SIZE, IMAGE_SIZE], "text_embeddings": [1, PROMPT_SLOTS, EMBEDDING]}
SOURCE_DETECTOR_OUTPUTS = {
    "output0": [1, 4 + PROMPT_SLOTS + MASK_COEFFICIENTS, ANCHORS],
    "output1": [1, MASK_COEFFICIENTS, IMAGE_SIZE // 4, IMAGE_SIZE // 4],
}

# The graphs the compiler takes. The host looks each token up in the token table and marks the end-of-text token in a
# one-hot selector. prompt_mask is 1 for each slot that holds a class embedding and 0 for the others.
TEXT_INPUTS = {"token_embeddings": [1, EMBEDDING, 1, CONTEXT_TOKENS], "eos_selector": [1, 1, 1, CONTEXT_TOKENS]}
TEXT_OUTPUTS = {"class_embedding": [1, EMBEDDING, 1, 1]}
# region_mask is 1 in each grid cell of the example region and 0 elsewhere. The class embedding is a unit vector, as
# the text encoder's: either fills a detector slot.
VISUAL_INPUTS = SOURCE_VISUAL_INPUTS
VISUAL_OUTPUTS = TEXT_OUTPUTS
DETECTOR_INPUTS = {**SOURCE_DETECTOR_INPUTS, "prompt_mask": [1, PROMPT_SLOTS]}
DETECTOR_OUTPUTS = {
    **{f"bbox_{level}": [1, 4, grid, grid] for level, grid in enumerate(GRIDS)},
    **{f"class_logit_{level}": [1, PROMPT_SLOTS, grid, grid] for level, grid in enumerate(GRIDS)},
    **{f"mask_coeff_{level}": [1, MASK_COEFFICIENTS, grid, grid] for level, grid in enumerate(GRIDS)},
    "mask_proto": SOURCE_DETECTOR_OUTPUTS["output1"],
}
# Per level, from P3 to P5: the box distances (left, top, right, bottom in strides) of the last convolution of the
# box branch cv2, and the class logits of BNContrastiveHead cv4, which scores the class embedding branch cv3's last
# convolution against the normalized text embeddings. These are the tensors upstream decodes into output0.
HEAD = "/model.23"
BOX_HEADS = {f"bbox_{level}": f"{HEAD}/cv2.{level}/cv2.{level}.2/Conv_output_0" for level in range(len(STRIDES))}
CLASS_EMBEDDINGS = [f"{HEAD}/cv3.{level}/cv3.{level}.2/Conv_output_0" for level in range(len(STRIDES))]
CLASS_HEADS = {f"class_logit_{level}": f"{HEAD}/cv4.{level}/Add_output_0" for level in range(len(STRIDES))}
# Per level, the mask coefficients of the last convolution of the one-to-many mask branch cv5, and the prototypes
# Proto26 exports as output1, after the SiLU that closes it. Upstream multiplies the two into masks.
MASK_HEADS = {f"mask_coeff_{level}": f"{HEAD}/cv5.{level}/cv5.{level}.2/Conv_output_0" for level in range(len(STRIDES))}
PROTO_HEAD = "output1"
# Ultralytics' SAVPE in the exported get_visual_pe: cv6's attention maps [1, 16, 80, 80], one per group of 32 embedding
# channels, from the prompt features cv4 and the mask convolution cv5; the embedding features cv3 [1, 512, 80, 80]; and
# the normalization of the pooled embedding. Upstream reshapes the mask and the prompt features for a batch of prompts
# on their way into cv5 and cv6's Concat.
SAVPE = "/savpe"
SAVPE_GROUPS = 16
SAVPE_ATTENTION = f"{SAVPE}/cv6/cv6.1/Conv_output_0"
SAVPE_FEATURES = f"{SAVPE}/cv3/Conv_output_0"
SAVPE_PROMPT_FEATURES = f"{SAVPE}/cv4/Conv_output_0"
SAVPE_MASK_CONV = f"{SAVPE}/cv5/Conv"
SAVPE_ATTENTION_CONCAT = f"{SAVPE}/Concat_2"
SAVPE_NORMALIZATION = f"{SAVPE}/Clip"


def prepare_model(
    text_encoder: Path, visual_prompt_encoder: Path, detector: Path, output_dir: Path
) -> tuple[Path, Path, Path, Path]:
    """Write the compiler's text encoder, visual prompt encoder and detector and the token table, from the graphs
    convert.py exported."""
    output_dir.mkdir(parents=True, exist_ok=True)

    source_text = onnx.load(text_encoder)
    graph.require_interface(source_text, SOURCE_TEXT_INPUTS, SOURCE_TEXT_OUTPUTS)
    token_table = source_token_table(source_text)
    text = finalize_graph(four_d_text_encoder(source_text))

    visual = four_d_visual_prompt_encoder(onnx.load(visual_prompt_encoder))
    finite_clip_bounds(visual)
    visual = finalize_graph(visual)

    source_detector = onnx.load(detector)
    graph.require_interface(source_detector, SOURCE_DETECTOR_INPUTS, SOURCE_DETECTOR_OUTPUTS)
    masked = masked_raw_heads(source_detector)
    finite_clip_bounds(masked)
    prepared_detector = finalize_graph(masked)

    graphs = {"text_encoder.onnx": text, "visual_prompt_encoder.onnx": visual, "detector.onnx": prepared_detector}
    for name, prepared in graphs.items():
        onnx.save(prepared, output_dir / name)
    table = output_dir / "token_embedding_table.npy"
    np.save(table, token_table, allow_pickle=False)

    return (*(output_dir / name for name in graphs), table)


def token_lookup(token_ids: np.ndarray, table: np.ndarray) -> dict[str, np.ndarray]:
    """The text encoder's inputs for one prompt's token IDs [T]: each token's embedding along the width of
    [1, 512, 1, T], and a one-hot selector of the end-of-text token, the highest ID, which get_text_pe pools."""
    graph.require(token_ids.shape == (CONTEXT_TOKENS,), f"expected {CONTEXT_TOKENS} token IDs, got {token_ids.shape}")
    selector = np.zeros(TEXT_INPUTS["eos_selector"], np.float32)
    selector[0, 0, 0, int(np.argmax(token_ids))] = 1

    return {"token_embeddings": table[token_ids].T[None, :, None, :].astype(np.float32), "eos_selector": selector}


def source_token_table(model: onnx.ModelProto) -> np.ndarray:
    """The token embedding table [vocabulary, 512], which the host indexes by token ID instead of the graph's Gather."""
    weights = graph.Weights(model)
    lookup = weights.node("/text/token_embedding/Gather", "Gather")
    table = weights.constants.get(lookup.input[0])
    graph.require(table is not None and table.ndim == 2 and table.shape[1] == EMBEDDING, "no token embedding table")

    return np.ascontiguousarray(table, np.float32)


def four_d_text_encoder(model: onnx.ModelProto) -> onnx.ModelProto:
    """The text tower, reprta and both normalizations of the exported graph, from token embeddings on the host.

    The MLA runs a transformer whose tokens lie along the width of a [1, C, 1, T] map: linear layers become 1x1
    convolutions, LayerNorm normalizes a [1, 1, T, C] view, and each attention product is one Einsum over all heads
    stacked on the height axis. The exported graph's int64 token lookup and its ArgMax pooling of the end-of-text
    token have no MLA form, so the host does the lookup, and the graph pools with the one-hot eos_selector instead.
    Every weight comes from the exported graph, and convert.py checks the result against PyTorch.
    """
    weights = graph.Weights(model)
    builder = graph.GraphBuilder("/text4d")

    position = weights.input("/text/Add", "Add", 1, [CONTEXT_TOKENS, EMBEDDING])
    position = builder.constant("position", position.T[None, :, None, :])
    x = builder.op("Add", ["token_embeddings", position], "position")[0]
    for layer in range(TEXT_LAYERS):
        x = text_block(builder, weights, x, layer)

    x = layer_norm(builder, weights, x, "/text/ln_final/LayerNormalization", "ln_final")
    pooled = builder.op("Mul", [x, "eos_selector"], "eos")[0]
    pooled = builder.op("ReduceSum", [pooled, builder.constant("width_axis", np.array([3]))], "pool", keepdims=1)[0]
    projection = weights.input("/text/MatMul", "MatMul", 1, [EMBEDDING, EMBEDDING])
    features = conv(builder, pooled, projection, None, "projection")
    features = l2_normalize(builder, weights, features, "/Clip", "normalize")

    # reprta, Ultralytics' Residual(SwiGLUFFN): features + w3(silu(x1) * x2), with x1 and x2 the halves of w12.
    for gemm in ("/reprta/m/w12/Gemm", "/reprta/m/w3/Gemm"):
        graph.require(weights.attribute(gemm, "Gemm", "transB") == 1, f"{gemm} does not multiply by its transpose")
    w12 = weights.input("/reprta/m/w12/Gemm", "Gemm", 1, [2 * REPRTA_HIDDEN, EMBEDDING])
    b12 = weights.input("/reprta/m/w12/Gemm", "Gemm", 2, [2 * REPRTA_HIDDEN])
    w3 = weights.input("/reprta/m/w3/Gemm", "Gemm", 1, [EMBEDDING, REPRTA_HIDDEN])
    b3 = weights.input("/reprta/m/w3/Gemm", "Gemm", 2, [EMBEDDING])
    halves = builder.constant("reprta/halves", np.array([REPRTA_HIDDEN] * 2))
    w12_out = conv(builder, features, w12.T, b12, "reprta/w12")
    gate, value = builder.op("Split", [w12_out, halves], "reprta/split", 2, axis=1)
    gate = builder.op("Mul", [gate, builder.op("Sigmoid", [gate], "reprta/sigmoid")[0]], "reprta/silu")[0]
    hidden = builder.op("Mul", [gate, value], "reprta/gate")[0]
    embedding = builder.op("Add", [features, conv(builder, hidden, w3.T, b3, "reprta/w3")], "reprta/residual")[0]
    embedding = l2_normalize(builder, weights, embedding, "/Clip_1", "class_embedding")

    return builder.model(
        TEXT_INPUTS, TEXT_OUTPUTS, {"class_embedding": embedding}, onnx_opset_version(), model.ir_version
    )


def text_block(builder: graph.GraphBuilder, weights: graph.Weights, x: str, layer: int) -> str:
    """One pre-norm residual block: causal self-attention, then the GELU MLP."""
    source, name = f"/text/transformer/resblocks.{layer}", f"block{layer}"
    width, head_width = EMBEDDING, EMBEDDING // TEXT_HEADS

    # The exported graph scales queries and keys by d^-1/4 each. Both scales fold into the query projection.
    scale = weights.input(f"{source}/attn/Mul", "Mul", 1, []) * weights.input(f"{source}/attn/Mul_1", "Mul", 1, [])
    graph.require(np.isclose(scale, head_width**-0.5), f"{source}: attention scale {scale}")
    projections, biases = [], []
    for suffix, factor in (("", scale), ("_1", 1.0), ("_2", 1.0)):
        projections.append(weights.input(f"{source}/attn/MatMul{suffix}", "MatMul", 1, [width, width]) * factor)
        biases.append(weights.constant(f"{source}/attn/Add{suffix}", "Add", [width]) * factor)
    causal = causal_mask(weights.input(f"{source}/attn/Add_3", "Add", 1, [CONTEXT_TOKENS, CONTEXT_TOKENS]), source)

    normed = layer_norm(builder, weights, x, f"{source}/ln_1/LayerNormalization", f"{name}/ln_1")
    qkv = conv(builder, normed, np.concatenate(projections, axis=1), np.concatenate(biases), f"{name}/qkv")
    thirds = builder.constant(f"{name}/thirds", np.array([width] * 3))
    parts = builder.op("Split", [qkv, thirds], f"{name}/split", 3, axis=1)
    query, key, value = (
        stack_heads(builder, part, f"{name}/{role}") for part, role in zip(parts, ("q", "k", "v"), strict=True)
    )
    scores = builder.op("Einsum", [query, key], f"{name}/scores", equation="nchw,nchq->nqhw")[0]
    scores = builder.op("Add", [scores, builder.constant(f"{name}/causal_mask", causal)], f"{name}/mask")[0]
    weights_per_key = builder.op("Softmax", [scores], f"{name}/softmax", axis=1)[0]
    attended = builder.op("Einsum", [weights_per_key, value], f"{name}/attend", equation="nchw,nqhc->nqhw")[0]
    out = weights.input(f"{source}/attn/out_proj/MatMul", "MatMul", 1, [width, width])
    out_bias = weights.constant(f"{source}/attn/out_proj/Add", "Add", [width])
    attended = conv(builder, unstack_heads(builder, attended, f"{name}/merge"), out, out_bias, f"{name}/out_proj")
    x = builder.op("Add", [x, attended], f"{name}/attention_residual")[0]

    normed = layer_norm(builder, weights, x, f"{source}/ln_2/LayerNormalization", f"{name}/ln_2")
    fc = weights.input(f"{source}/mlp/c_fc/MatMul", "MatMul", 1, [width, TEXT_HIDDEN])
    fc_bias = weights.constant(f"{source}/mlp/c_fc/Add", "Add", [TEXT_HIDDEN])
    proj = weights.input(f"{source}/mlp/c_proj/MatMul", "MatMul", 1, [TEXT_HIDDEN, width])
    proj_bias = weights.constant(f"{source}/mlp/c_proj/Add", "Add", [width])
    hidden = gelu(builder, conv(builder, normed, fc, fc_bias, f"{name}/c_fc"), f"{name}/gelu")

    return builder.op("Add", [x, conv(builder, hidden, proj, proj_bias, f"{name}/c_proj")], f"{name}/mlp_residual")[0]


def causal_mask(source: np.ndarray, name: str) -> np.ndarray:
    """The exported [query, key] mask, 0 up to the query and -inf after it, as finite [1, key, 1, query] scores."""
    future = np.triu(np.ones_like(source, dtype=bool), k=1)
    graph.require(np.all(source[~future] == 0) and np.all(np.isneginf(source[future])), f"{name}: mask not causal")

    return np.where(future, np.float32(CAUSAL_MASK), np.float32(0)).T[None, :, None, :]


def stack_heads(builder: graph.GraphBuilder, x: str, name: str) -> str:
    """[1, C, 1, T] to [1, C / heads, heads, T]: each head's channels on its own row."""
    sizes = builder.constant(f"{name}/head_channels", np.array([EMBEDDING // TEXT_HEADS] * TEXT_HEADS))
    heads = builder.op("Split", [x, sizes], f"{name}/split_heads", TEXT_HEADS, axis=1)

    return builder.op("Concat", heads, f"{name}/stack_heads", axis=2)[0]


def unstack_heads(builder: graph.GraphBuilder, x: str, name: str) -> str:
    rows = builder.constant(f"{name}/rows", np.ones(TEXT_HEADS, np.int64))
    heads = builder.op("Split", [x, rows], f"{name}/split_rows", TEXT_HEADS, axis=2)

    return builder.op("Concat", heads, f"{name}/concat_heads", axis=1)[0]


def layer_norm(builder: graph.GraphBuilder, weights: graph.Weights, x: str, source: str, name: str) -> str:
    """LayerNorm over the channels of [1, C, 1, T], computed on its [1, 1, T, C] view."""
    scale = weights.input(source, "LayerNormalization", 1, [EMBEDDING])
    bias = weights.input(source, "LayerNormalization", 2, [EMBEDDING])
    epsilon = weights.attribute(source, "LayerNormalization", "epsilon")

    tokens_last = builder.op("Transpose", [x], f"{name}/to_tokens", perm=[0, 2, 3, 1])[0]
    normed = builder.op(
        "LayerNormalization",
        [tokens_last, builder.constant(f"{name}/scale", scale), builder.constant(f"{name}/bias", bias)],
        f"{name}/norm",
        axis=-1,
        epsilon=epsilon,
    )[0]

    return builder.op("Transpose", [normed], f"{name}/to_channels", perm=[0, 3, 1, 2])[0]


def conv(builder: graph.GraphBuilder, x: str, weight: np.ndarray, bias: np.ndarray | None, name: str) -> str:
    """x @ weight + bias over the channels, weight stored [in, out] as the exported MatMul stores it."""
    kernel = builder.constant(f"{name}/weight", weight.T[:, :, None, None].astype(np.float32))
    inputs = [x, kernel] if bias is None else [x, kernel, builder.constant(f"{name}/bias", bias.astype(np.float32))]

    return builder.op("Conv", inputs, f"{name}/conv")[0]


def gelu(builder: graph.GraphBuilder, x: str, name: str) -> str:
    """The exact GELU, x * (1 + erf(x / sqrt 2)) / 2, as the exported graph computes it."""
    scaled = builder.op("Div", [x, builder.constant(f"{name}/sqrt2", np.array(np.sqrt(2), np.float32))], f"{name}/div")
    erf = builder.op("Erf", scaled, f"{name}/erf")[0]
    shifted = builder.op("Add", [erf, builder.constant(f"{name}/one", np.array(1, np.float32))], f"{name}/add")[0]
    product = builder.op("Mul", [x, shifted], f"{name}/mul")[0]

    return builder.op("Mul", [product, builder.constant(f"{name}/half", np.array(0.5, np.float32))], f"{name}/half")[0]


def l2_normalize(builder: graph.GraphBuilder, weights: graph.Weights, x: str, source: str, name: str) -> str:
    """x divided by its channel norm, which the exported graph's Clip keeps above its epsilon."""
    epsilon = builder.constant(f"{name}/epsilon", weights.input(source, "Clip", 1, []))
    maximum = builder.constant(f"{name}/max", np.array(BF16_MAX, np.float32))
    norm = builder.op("ReduceL2", [x], f"{name}/norm", axes=[1], keepdims=1)[0]
    norm = builder.op("Clip", [norm, epsilon, maximum], f"{name}/clip")[0]

    return builder.op("Div", [x, norm], f"{name}/div")[0]


def four_d_visual_prompt_encoder(model: onnx.ModelProto) -> onnx.ModelProto:
    """The exported get_visual_pe with SAVPE's masked softmax pooling in 4-D, for one example region.

    The backbone, the neck and SAVPE's convolutions stay as exported. Upstream gives each cell outside the region the
    float32 minimum as attention score, flattens the grid, and pools each group of 32 embedding channels with one
    MatMul over a 5-D view. Here a cell outside the region scores REGION_MASK, the grid's rows are laid along the width
    of [1, C, 1, 6400] by Split and Concat, the softmax runs over that width, and each group's pooling is a multiply
    and a width sum. With one prompt, upstream's reshapes of the mask and the prompt features keep their shapes, so cv5
    and cv6 read both directly. The pooled embedding is L2-normalized, as upstream's, and leaves out upstream's axis
    of prompts: [1, 512, 1, 1], as the text encoder's.
    """
    graph.require_interface(model, SOURCE_VISUAL_INPUTS, SOURCE_VISUAL_OUTPUTS)
    weights = graph.Weights(model)
    for value in (SAVPE_ATTENTION, SAVPE_FEATURES, SAVPE_PROMPT_FEATURES):
        graph.require(any(value in node.output for node in model.graph.node), f"no SAVPE tensor {value}")
    skip_shape_preserving_chain(model, weights.node(SAVPE_MASK_CONV, "Conv"), "region_mask")
    skip_shape_preserving_chain(model, weights.node(SAVPE_ATTENTION_CONCAT, "Concat"), SAVPE_PROMPT_FEATURES)

    # The exported output becomes an inner value until prune drops upstream's pooling.
    rename_value(model, "class_embedding", f"{SAVPE}/upstream_class_embedding")
    builder = graph.GraphBuilder("/savpe4d")
    mask = "region_mask"
    kept = builder.op("Mul", [SAVPE_ATTENTION, mask], "kept")[0]
    outside = builder.op("Sub", [mask, builder.constant("one", np.array(1, np.float32))], "outside")[0]
    offset = builder.op("Mul", [outside, builder.constant("score", np.array(-REGION_MASK, np.float32))], "offset")[0]
    scores = to_width(builder, builder.op("Add", [kept, offset], "scores")[0], "scores")
    attention = builder.op("Softmax", [scores], "softmax", axis=3)[0]

    features = to_width(builder, SAVPE_FEATURES, "features")
    group_channels = builder.constant("group_channels", np.array([EMBEDDING // SAVPE_GROUPS] * SAVPE_GROUPS))
    feature_groups = builder.op("Split", [features, group_channels], "feature_groups", SAVPE_GROUPS, axis=1)
    attention_maps = builder.constant("attention_maps", np.ones(SAVPE_GROUPS, np.int64))
    attention_groups = builder.op("Split", [attention, attention_maps], "attention_groups", SAVPE_GROUPS, axis=1)
    width_axis = builder.constant("width_axis", np.array([3]))
    pooled = []
    for group, (feature, weight) in enumerate(zip(feature_groups, attention_groups, strict=True)):
        weighted = builder.op("Mul", [feature, weight], f"group{group}/weighted")[0]
        pooled.append(builder.op("ReduceSum", [weighted, width_axis], f"group{group}/pool", keepdims=1)[0])
    embedding = builder.op("Concat", pooled, "embedding", axis=1)[0]
    embedding = l2_normalize(builder, weights, embedding, SAVPE_NORMALIZATION, "class_embedding")

    model.graph.node.extend(builder.nodes)
    model.graph.initializer.extend(builder.initializers)
    del model.graph.output[:]
    model.graph.output.append(helper.make_tensor_value_info(embedding, onnx.TensorProto.FLOAT, None))
    prune(model)
    rename_value(model, embedding, "class_embedding")
    del model.graph.output[:]
    model.graph.output.extend(
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in VISUAL_OUTPUTS.items()
    )

    return model


def skip_shape_preserving_chain(model: onnx.ModelProto, node: onnx.NodeProto, source: str) -> None:
    """Make node read source instead of its first input, which only Reshape and Expand compute from source, keeping
    its shape, in place."""
    producers = {value: producer for producer in model.graph.node for value in producer.output}
    value = node.input[0]
    while value != source:
        producer = producers.get(value)
        graph.require(
            producer is not None and producer.op_type in {"Reshape", "Expand"},
            f"{node.name} reads {node.input[0]}, not a reshape of {source}",
        )
        value = producer.input[0]

    inferred = onnx.shape_inference.infer_shapes(model)
    known = shapes([*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output])
    graph.require(known.get(node.input[0]) == known.get(source), f"{node.name}: {node.input[0]} reshapes {source}")
    node.input[0] = source


def to_width(builder: graph.GraphBuilder, x: str, name: str) -> str:
    """[1, C, H, W] to [1, C, 1, H * W], row after row along the width, as upstream flattens the grid."""
    rows = builder.constant(f"{name}/rows", np.ones(MASK_GRID, np.int64))
    split = builder.op("Split", [x, rows], f"{name}/split_rows", MASK_GRID, axis=2)

    return builder.op("Concat", split, f"{name}/to_width", axis=3)[0]


def masked_raw_heads(model: onnx.ModelProto) -> onnx.ModelProto:
    """Cut the detector at each level's box distances, class logits and mask coefficients and at the prototypes, and
    give the logits a prompt mask.

    Upstream decodes these heads into output0 and multiplies the mask coefficients with the prototypes. The cut leaves
    both to the host, as BoxDecode's YoloV26Seg expects. A slot whose prompt_mask is 0 gets MASKED_LOGIT whatever its
    embedding holds: zero embeddings would still score the level's bias.
    """
    producers = {value: node for node in model.graph.node for value in node.output}
    for name, head in {**BOX_HEADS, **MASK_HEADS}.items():
        graph.require(head in producers and producers[head].op_type == "Conv", f"no Conv produces {head}")
        rename_value(model, head, name)
    for head in CLASS_HEADS.values():
        graph.require(head in producers and producers[head].op_type == "Add", f"no Add produces {head}")
    # The prototypes end with Proto26's SiLU, whose Mul upstream exports as output1.
    silu = producers.get(PROTO_HEAD)
    graph.require(silu is not None and silu.op_type == "Mul", f"no SiLU Mul produces {PROTO_HEAD}")
    rename_value(model, PROTO_HEAD, "mask_proto")

    builder = graph.GraphBuilder("/prompt_mask")
    per_channel = builder.constant("shape", np.array([1, PROMPT_SLOTS, 1, 1]))
    slots = builder.op("Reshape", ["prompt_mask", per_channel], "slots")[0]
    unused = builder.op("Sub", [slots, builder.constant("one", np.array(1, np.float32))], "unused")[0]
    offset = builder.op("Mul", [unused, builder.constant("logit", np.array(-MASKED_LOGIT, np.float32))], "offset")[0]
    for name, head in CLASS_HEADS.items():
        kept = builder.op("Mul", [head, slots], f"{name}/keep")[0]
        builder.op("Add", [kept, offset], f"{name}/mask", [name])

    model.graph.node.extend(builder.nodes)
    model.graph.initializer.extend(builder.initializers)
    model.graph.input.append(helper.make_tensor_value_info("prompt_mask", onnx.TensorProto.FLOAT, [1, PROMPT_SLOTS]))
    del model.graph.output[:]
    model.graph.output.extend(
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in DETECTOR_OUTPUTS.items()
    )
    prune(model)

    return model


def finite_clip_bounds(model: onnx.ModelProto) -> None:
    """Bound open-ended Clip maxima with BF16_MAX, in place, because BF16 compilation requires finite clamp bounds."""
    for node in model.graph.node:
        if node.op_type == "Clip" and (len(node.input) == 2 or not node.input[2]):
            name = node.name + "/finite_max"
            model.graph.initializer.append(numpy_helper.from_array(np.array(BF16_MAX, np.float32), name))
            if len(node.input) == 2:
                node.input.append(name)
            else:
                node.input[2] = name
