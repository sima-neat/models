"""Cut YOLOE-26-seg-pf's prompt-free graph at its raw heads and move the vocabulary of strides 8 and 16 to the host."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnx
from model_utils.onnx_graph import finalize_graph, index_graph, prune, rename_value
from onnx import helper, numpy_helper
from utils import surgery_helpers as graph

IMAGE_SIZE = 640
STRIDES = (8, 16, 32)
GRIDS = [IMAGE_SIZE // stride for stride in STRIDES]
# The built-in vocabulary of the -seg-pf checkpoints: one name per class.
VOCABULARY = 4585
MASK_COEFFICIENTS = 32
# Ultralytics' LRPC head proposes objects at strides 8 and 16 and scores the vocabulary only where a proposal passes.
# At stride 32 it scores the vocabulary at every cell.
PROPOSAL_LEVELS = (0, 1)
VOCABULARY_LEVEL = 2
# The ONNX dimension of a size only a run knows: the anchors upstream's proposal filter keeps.
KEPT_ANCHORS = 0

# The graph convert.py exports: Ultralytics' YOLOE predict on one 640x640 image, which decodes the one-to-many branch
# into boxes, class scores and mask coefficients of the kept anchors, and the mask prototypes.
SOURCE_INPUTS = {"images": [1, 3, IMAGE_SIZE, IMAGE_SIZE]}
SOURCE_OUTPUTS = {
    "output0": [1, 4 + VOCABULARY + MASK_COEFFICIENTS, KEPT_ANCHORS],
    "output1": [1, MASK_COEFFICIENTS, IMAGE_SIZE // 4, IMAGE_SIZE // 4],
}

# The graph the compiler takes, in output order: per level the box distances (left, top, right, bottom in strides);
# at strides 8 and 16 the proposal logit and the class feature the vocabulary scores; at stride 32 the vocabulary's
# logits; per level the mask coefficients; then the mask prototypes. The class feature's width depends on the size.
INPUTS = SOURCE_INPUTS
OUTPUTS = (
    *(f"bbox_{level}" for level in range(len(STRIDES))),
    *(f"proposal_logit_{level}" for level in PROPOSAL_LEVELS),
    *(f"class_feature_{level}" for level in PROPOSAL_LEVELS),
    f"class_logit_{VOCABULARY_LEVEL}",
    *(f"mask_coeff_{level}" for level in range(len(STRIDES))),
    "mask_proto",
)
# Per level, the operations of Ultralytics' LRPC head that end where upstream decodes: the box convolution loc on the
# box branch cv2, and the mask coefficient branch cv5's last convolution; at strides 8 and 16 the proposal convolution
# pf on the class branch cv3, whose input is the class feature, and the vocabulary layer, a MatMul and an Add on that
# feature at the proposed anchors; at stride 32 the vocabulary convolution on the class feature. The prototypes are
# Proto26's, after the SiLU that closes it, which upstream exports as output1.
HEAD = "/model.23"
BOX_CONVS = {f"bbox_{level}": f"{HEAD}/lrpc.{level}/loc/Conv" for level in range(len(STRIDES))}
PROPOSAL_CONVS = {f"proposal_logit_{level}": f"{HEAD}/lrpc.{level}/pf/Conv" for level in PROPOSAL_LEVELS}
VOCABULARY_LAYERS = {
    level: (f"{HEAD}/lrpc.{level}/vocab/MatMul", f"{HEAD}/lrpc.{level}/vocab/Add") for level in PROPOSAL_LEVELS
}
VOCABULARY_CONV = f"{HEAD}/lrpc.{VOCABULARY_LEVEL}/vocab/Conv"
MASK_CONVS = {f"mask_coeff_{level}": f"{HEAD}/cv5.{level}/cv5.{level}.2/Conv" for level in range(len(STRIDES))}
PROTO_HEAD = "output1"
# Upstream reads one channel of each proposal convolution, the first, through a Gather on the channel axis (LRPCHead:
# pf(cls_feat)[:, 0]). YOLOE-26n-seg-pf's convolutions have 512 channels, the other sizes' one; the cut keeps only the
# channel upstream reads.
PROPOSAL_CHANNEL = 0
# What lies between a class feature and its vocabulary MatMul: upstream flattens the grid, puts the anchors first and
# gathers the proposed ones.
FEATURE_TO_VOCABULARY = ("Reshape", "Transpose", "Gather")


def prepare_model(source: Path, names: Sequence[str], output_dir: Path) -> tuple[Path, Path]:
    """Write the compiler's graph and the vocabulary file, from the graph convert.py exported and the checkpoint's
    names in class order."""
    output_dir.mkdir(parents=True, exist_ok=True)
    graph.require(len(names) == VOCABULARY and len(set(names)) == VOCABULARY, f"{len(names)} names")

    model = onnx.load(source)
    graph.require_interface(model, SOURCE_INPUTS, SOURCE_OUTPUTS)
    weights, biases = host_vocabulary(model)
    prepared = finalize_graph(raw_heads(model))

    graph_path, vocabulary_path = output_dir / "model.onnx", output_dir / "vocabulary.npz"
    onnx.save(prepared, graph_path)
    # Each level's weight is stored [features, names], as the exported MatMul multiplies the features by it.
    np.savez(
        vocabulary_path,
        names=np.array(names),
        **{f"weight_{level}": weight for level, weight in zip(PROPOSAL_LEVELS, weights, strict=True)},
        **{f"bias_{level}": bias for level, bias in zip(PROPOSAL_LEVELS, biases, strict=True)},
    )

    return graph_path, vocabulary_path


def output_shapes(class_features: int) -> dict[str, list[int]]:
    """The prepared graph's outputs and their shapes, for a size whose class feature has this width."""
    channels = {"bbox": 4, "proposal_logit": 1, "class_feature": class_features, "class_logit": VOCABULARY}
    shapes = {}
    for name in OUTPUTS[:-1]:
        role, level = name.rsplit("_", 1)
        grid = GRIDS[int(level)]
        shapes[name] = [1, channels.get(role, MASK_COEFFICIENTS), grid, grid]

    return {**shapes, "mask_proto": SOURCE_OUTPUTS["output1"]}


def host_vocabulary(model: onnx.ModelProto) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The vocabulary layer of strides 8 and 16 as the exported graph holds it: per level its float32 weight
    [features, names] and bias [names]."""
    weights = graph.Weights(model)
    found_weights, found_biases = [], []
    for level, (matmul, add) in VOCABULARY_LAYERS.items():
        feature = weights.node(PROPOSAL_CONVS[f"proposal_logit_{level}"], "Conv").input[0]
        graph.require(
            graph.reads_through(model, weights.node(matmul, "MatMul").input[0], feature, FEATURE_TO_VOCABULARY),
            f"{matmul} does not score the class feature {feature}",
        )
        weight = weights.constants.get(weights.node(matmul, "MatMul").input[1])
        graph.require(weight is not None and weight.ndim == 2 and weight.shape[1] == VOCABULARY, f"{matmul} weight")
        found_weights.append(np.ascontiguousarray(weight, np.float32))
        found_biases.append(np.ascontiguousarray(weights.constant(add, "Add", [VOCABULARY]), np.float32))
    graph.require(found_weights[0].shape == found_weights[1].shape, "the vocabulary levels differ in width")

    return found_weights, found_biases


def raw_heads(model: onnx.ModelProto) -> onnx.ModelProto:
    """Cut the graph at each level's raw heads and at the prototypes, in place, and return it.

    Upstream filters the anchors of strides 8 and 16 by their proposals, scores the vocabulary at the kept ones and
    decodes every head into output0. The cut leaves all of that to the host, so the graph has static shapes: the
    proposal logits and class features of strides 8 and 16 leave the graph, and the stride-32 vocabulary convolution
    stays in it.
    """
    for conv in PROPOSAL_CONVS.values():
        keep_read_proposal_channel(model, conv)
    weights = graph.Weights(model)
    heads = {name: weights.node(node, "Conv").output[0] for name, node in {**BOX_CONVS, **PROPOSAL_CONVS}.items()}
    for level in PROPOSAL_LEVELS:
        heads[f"class_feature_{level}"] = weights.node(PROPOSAL_CONVS[f"proposal_logit_{level}"], "Conv").input[0]
    heads[f"class_logit_{VOCABULARY_LEVEL}"] = weights.node(VOCABULARY_CONV, "Conv").output[0]
    heads.update({name: weights.node(node, "Conv").output[0] for name, node in MASK_CONVS.items()})
    # The prototypes end with Proto26's SiLU, whose Mul upstream exports as output1.
    producers = {value: node for node in model.graph.node for value in node.output}
    silu = producers.get(PROTO_HEAD)
    graph.require(silu is not None and silu.op_type == "Mul", f"no SiLU Mul produces {PROTO_HEAD}")
    heads["mask_proto"] = PROTO_HEAD

    for name in OUTPUTS:
        rename_value(model, heads[name], name)
    class_features = weights.constants[weights.node(VOCABULARY_CONV, "Conv").input[1]].shape[1]
    del model.graph.output[:]
    model.graph.output.extend(
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)
        for name, shape in output_shapes(class_features).items()
    )
    prune(model)

    return model


def keep_read_proposal_channel(model: onnx.ModelProto, name: str) -> None:
    """Reduce the named proposal convolution, in place, to the one output channel upstream reads."""
    weights = graph.Weights(model)
    conv = weights.node(name, "Conv")
    readers = index_graph(model).users[conv.output[0]]
    read = False
    if (
        len(readers) == 1
        and readers[0] is not None
        and readers[0].op_type == "Gather"
        and readers[0].input[0] == conv.output[0]
    ):
        index = weights.constants.get(readers[0].input[1])
        axis = next((helper.get_attribute_value(item) for item in readers[0].attribute if item.name == "axis"), 0)
        read = index is not None and index.ndim == 0 and int(index) == PROPOSAL_CHANNEL and axis == 1
    graph.require(read, f"{name} is not read at channel {PROPOSAL_CHANNEL} alone")
    initializers = {item.name: item for item in model.graph.initializer}
    for value in conv.input[1:]:
        graph.require(value in initializers, f"{name}: {value} is not a stored constant")
        kept = numpy_helper.to_array(initializers[value])[PROPOSAL_CHANNEL : PROPOSAL_CHANNEL + 1]
        initializers[value].CopyFrom(numpy_helper.from_array(kept, value))
