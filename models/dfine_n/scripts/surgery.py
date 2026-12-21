"""Split D-FINE Nano at proposal selection and adapt the decoder for compilation.

convert.py checks the split graphs against the original export. compile.py reads
the component interfaces below. quantize.py owns mixed-precision settings.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from onnx.helper import make_node
from utils import surgery_helpers as graph
from utils.surgery_helpers import CLASSES, HEADS, IMAGE_SIZE, QUERY_COUNT, TOKENS, WIDTH

MODEL_ID = "dfine_n"
DECODER_LAYERS = 3
# Integral distribution bins per box side: max_num_bins + 1.
BINS = 33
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


def prepare_model(source, destination):
    """Write the two component graphs: the split backbone and the rewritten decoder."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)

    backbone, decoder = split_model(onnx.load(source))
    decoder = per_head_attention(decoder)
    decoder = batch_preserving_integral(decoder)
    decoder = bounded_reference_logits(decoder)
    graph.validate_decoder(decoder, DECODER_LAYERS)

    backbone_path = destination / "backbone.onnx"
    decoder_path = destination / "decoder.onnx"
    onnx.save(backbone, backbone_path)
    onnx.save(decoder, decoder_path)

    return backbone_path, decoder_path


def split_model(model):
    """Split around the CPU step that selects the top 300 proposals."""
    graph.validate_source(model, MODEL_ID, INPUT_SHAPE, OUTPUTS)
    model = graph.infer_and_freeze_shapes(model)
    backbone_outputs, decoder_inputs = graph.proposal_boundary(model, OUTPUTS)

    backbone = graph.extract(model, ["input"], backbone_outputs)
    decoder = graph.extract(model, decoder_inputs, list(OUTPUTS))
    graph.rename(backbone, dict(zip(backbone_outputs, BACKBONE_OUTPUTS, strict=True)))
    graph.rename(decoder, dict(zip(decoder_inputs, DECODER_INPUTS, strict=True)))
    graph.validate_split(backbone, decoder)

    return backbone, decoder


def per_head_attention(model):
    """Sample each attention head on its own, as the compiler needs batch-one GridSample.

    Upstream folds the eight heads into the GridSample batch. Each head samples, weights
    and reduces its own channels, so separating the heads reorders no arithmetic.
    """
    model = deepcopy(model)
    for samples, transpose, value, grid, weights in graph.attention_layers(model, DECODER_LAYERS):
        base = transpose.name
        initializers = graph.attention_constants(base)
        nodes, heads = [], []
        for head in range(HEADS):
            prefix = f"{base}/head_{head}"
            nodes.extend(sample_head(base, prefix, samples, value, grid, weights))
            heads.append(f"{prefix}/output")

        nodes.append(make_node("Concat", heads, [transpose.output[0]], name=f"{base}/heads", axis=-1))
        graph.splice(model, transpose, nodes, initializers)

    return graph.prune(model)


def batch_preserving_integral(model):
    """Keep the batch axis through the Integral's softmax and projection.

    Upstream folds the queries and box sides into a (1200, 33) matrix, which the compiler
    would read as a batch. The same softmax and projection run on a (1, 1200, 33) view.
    """
    model = deepcopy(model)
    rows = QUERY_COUNT * 4
    for corners, project, output in graph.integral_projections(model, DECODER_LAYERS, BINS):
        base = output.name
        nodes = [
            make_node("Reshape", [corners, f"{base}/rows"], [f"{base}/corners"], name=f"{base}/corners"),
            make_node("Softmax", [f"{base}/corners"], [f"{base}/probabilities"], name=f"{base}/probabilities", axis=-1),
            make_node("Reshape", [project, f"{base}/column"], [f"{base}/project"], name=f"{base}/project"),
            make_node(
                "MatMul", [f"{base}/probabilities", f"{base}/project"], [f"{base}/expected"], name=f"{base}/expected"
            ),
            make_node("Reshape", [f"{base}/expected", f"{base}/boxes"], [output.output[0]], name=f"{base}/sides"),
        ]
        initializers = [
            graph.int64(f"{base}/rows", [1, rows, BINS]),
            graph.int64(f"{base}/column", [BINS, 1]),
            graph.int64(f"{base}/boxes", [1, QUERY_COUNT, 4]),
        ]
        graph.splice(model, output, nodes, initializers)

    return graph.prune(model)


def bounded_reference_logits(model):
    """Clip the original reference logits to avoid an inaccurate INT8 Log lookup in AFE.

    Even for BF16, the lookup covers too wide a range to preserve small differences.
    FP32 sigmoid saturation makes clipping an approximation that convert.py checks.
    """
    model = deepcopy(model)
    epsilon = np.float32(1e-5)
    lower, upper = "dfine_reference_logit_min", "dfine_reference_logit_max"
    log = graph.reference_log(model, epsilon, lower, upper)
    bound = np.float32(-np.log(epsilon))
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.array(-bound, np.float32), lower),
            numpy_helper.from_array(np.array(bound, np.float32), upper),
        ]
    )
    replacement = make_node(
        "Clip", ["reference_logits", lower, upper], list(log.output), name="bounded_reference_logits"
    )
    log.CopyFrom(replacement)

    return graph.prune(model)


def sample_head(base, prefix, samples, value, grid, weights):
    """Sample both feature levels and reduce the weighted points of one head."""
    nodes = [
        make_node("Gather", [value, prefix], [f"{prefix}/value"], name=f"{prefix}/value", axis=2),
        make_node("Transpose", [f"{prefix}/value"], [f"{prefix}/channels"], name=f"{prefix}/channels", perm=[0, 2, 1]),
        make_node("Gather", [grid, prefix], [f"{prefix}/grid"], name=f"{prefix}/grid", axis=2),
        make_node("Gather", [weights, prefix], [f"{prefix}/weights"], name=f"{prefix}/weights", axis=2),
        make_node("Unsqueeze", [f"{prefix}/weights", f"{base}/axis_1"], [f"{prefix}/weight"], name=f"{prefix}/weight"),
    ]
    sampled = []
    for level, sample in enumerate(samples):
        name = f"{prefix}/level_{level}"
        span = f"{base}/level_{level}"
        nodes += [
            make_node(
                "Slice",
                [f"{prefix}/channels", f"{span}/first_token", f"{span}/last_token", f"{base}/axis_2"],
                [f"{name}/tokens"],
                name=f"{name}/tokens",
            ),
            make_node("Reshape", [f"{name}/tokens", f"{span}/shape"], [f"{name}/map"], name=f"{name}/map"),
            make_node(
                "Slice",
                [f"{prefix}/grid", f"{span}/first_point", f"{span}/last_point", f"{base}/axis_2"],
                [f"{name}/grid"],
                name=f"{name}/grid",
            ),
            make_node(
                "GridSample",
                [f"{name}/map", f"{name}/grid"],
                [f"{name}/sampled"],
                name=f"{name}/sampled",
                **graph.attrs(sample),
            ),
        ]
        sampled.append(f"{name}/sampled")
    nodes += [
        make_node("Concat", sampled, [f"{prefix}/sampled"], name=f"{prefix}/sampled", axis=-1),
        make_node("Mul", [f"{prefix}/sampled", f"{prefix}/weight"], [f"{prefix}/weighted"], name=f"{prefix}/weighted"),
        make_node(
            "ReduceSum",
            [f"{prefix}/weighted", f"{base}/last"],
            [f"{prefix}/reduced"],
            name=f"{prefix}/reduced",
            keepdims=0,
        ),
        make_node("Transpose", [f"{prefix}/reduced"], [f"{prefix}/output"], name=f"{prefix}/output", perm=[0, 2, 1]),
    ]

    return nodes
