"""Provide convert.py with RT-DETRv2 R50vd-m's settings, its weights' new names and the comparison with PyTorch."""

import re

import numpy as np
from calibration import anchors, decode_boxes, proposal_order, select_queries
from model_utils.onnx_graph import open_session
from surgery import CLASSES, DECODER_INPUTS, QUERY_COUNT

# The R50vd-m edition as the Transformers model's settings. Its other settings have the library's defaults, which are
# those of the larger R50vd edition.
CONFIG = {"num_labels": CLASSES, "hidden_expansion": 0.5, "decoder_layers": 3}
# Tensors the authors' checkpoint stores and the model computes.
COMPUTED = ("decoder.anchors", "decoder.valid_mask")
# The authors' names and the Transformers model's, applied in order.
RENAMES = (
    (r"^backbone\.conv1\.conv1_(\d)\.", lambda m: f"model.backbone.model.embedder.embedder.{int(m[1]) - 1}."),
    (
        r"^backbone\.res_layers\.(\d)\.blocks\.(\d+)\.branch2([abc])\.",
        lambda m: f"model.backbone.model.encoder.stages.{m[1]}.layers.{m[2]}.layer.{'abc'.index(m[3])}.",
    ),
    # The first stage's shortcut keeps its size. The others average-pool before their convolution.
    (
        r"^backbone\.res_layers\.(\d)\.blocks\.(\d+)\.short\.conv\.(?=conv|norm)",
        r"model.backbone.model.encoder.stages.\1.layers.\2.shortcut.1.",
    ),
    (
        r"^backbone\.res_layers\.(\d)\.blocks\.(\d+)\.short\.",
        r"model.backbone.model.encoder.stages.\1.layers.\2.shortcut.",
    ),
    (r"^(model\.backbone\..*)\.conv\.", r"\1.convolution."),
    (r"^(model\.backbone\..*)\.norm\.", r"\1.normalization."),
    (r"^(encoder|decoder)\.input_proj\.(\d)\.conv\.", r"model.\1_input_proj.\2.0."),
    (r"^(encoder|decoder)\.input_proj\.(\d)\.norm\.", r"model.\1_input_proj.\2.1."),
    (r"^encoder\.encoder\.0\.layers\.0\.(.*)norm2\.", r"encoder.encoder.0.layers.0.\1final_layer_norm."),
    (r"^encoder\.encoder\.", r"model.encoder.aifi."),
    (r"^encoder\.", r"model.encoder."),
    (r"^decoder\.enc_output\.proj\.", r"model.enc_output.0."),
    (r"^decoder\.enc_output\.norm\.", r"model.enc_output.1."),
    (r"^decoder\.dec_bbox_head\.", r"model.decoder.bbox_embed."),
    (r"^decoder\.dec_score_head\.", r"model.decoder.class_embed."),
    (r"^decoder\.query_pos_head\.", r"model.decoder.query_pos_head."),
    (r"^decoder\.decoder\.", r"model.decoder."),
    (r"^decoder\.", r"model."),
    (r"\.cross_attn\.num_points_scale", r".encoder_attn.n_points_scale"),
    (r"\.cross_attn\.", r".encoder_attn."),
    (r"\.self_attn\.out_proj\.", r".self_attn.o_proj."),
    (r"\.linear([12])\.", r".mlp.fc\1."),
    (r"(layers\.\d\.)norm1\.", r"\1self_attn_layer_norm."),
    (r"(layers\.\d\.)norm2\.", r"\1encoder_attn_layer_norm."),
    (r"(layers\.\d\.)norm3\.", r"\1final_layer_norm."),
)


def renamed_weights(weights):
    """Give the authors' weights the names of the Transformers model."""
    renamed = {}
    for name, value in weights.items():
        # The checkpoint has six decoder layers, and the authors evaluate this edition with the first ones only.
        layer = re.match(r"decoder\.(?:decoder\.layers|dec_bbox_head|dec_score_head)\.(\d)\.", name)
        if name in COMPUTED or (layer and int(layer[1]) >= CONFIG["decoder_layers"]):
            continue

        for pattern, replacement in RENAMES:
            name = re.sub(pattern, replacement, name)
        if ".in_proj_" in name:
            # One matrix holds the self-attention's query, key and value projections.
            for projection, part in zip("qkv", value.chunk(3), strict=True):
                renamed[name.replace("in_proj_", f"{projection}_proj.")] = part
        else:
            renamed[name] = value

    return renamed


def compare_with_pytorch(detector, backbone, decoder, *, seeds, shape, tolerances):
    """Compare each query's score, normalized box and logits on seeded images, and return the largest differences."""
    import torch

    backbone_session, decoder_session = open_session(backbone), open_session(decoder)
    largest = dict.fromkeys(tolerances, 0.0)
    for seed in seeds:
        image = np.random.default_rng(seed).random(shape, dtype=np.float32)
        with torch.inference_mode():
            result = detector(pixel_values=torch.from_numpy(image), return_dict=True)
        expected_scores = result.enc_outputs_class.amax(-1)
        expected_order = expected_scores.topk(QUERY_COUNT, dim=1).indices[0].numpy()

        outputs = backbone_session.run(None, {"input": image})
        inputs = dict(zip(DECODER_INPUTS, select_queries(outputs), strict=True))
        boxes, logits = decode_boxes(decoder_session.run(None, inputs))

        expected_rows, rows = matching_queries(expected_order, proposal_order(outputs[-2]))
        compared = {
            "scores": (expected_scores.numpy(), outputs[-2]),
            "boxes": (result.pred_boxes[0].numpy()[expected_rows], boxes[0, rows]),
            "logits": (result.logits[0].numpy()[expected_rows], logits[0, rows]),
        }
        for name, (expected, actual) in compared.items():
            largest[name] = max(largest[name], largest_difference(name, expected, actual, *tolerances[name]))

    return largest


def largest_difference(name, expected, actual, share, tolerance):
    """The largest difference between two arrays, of which a share must agree within the tolerance."""
    differences = np.abs(actual - expected)
    if not np.quantile(differences, share) <= tolerance:
        raise ValueError(f"fewer than {share:.0%} of the {name} are within {tolerance} of PyTorch")
    return float(differences.max())


def matching_queries(expected_order, order):
    """Pair the rows that decode the same proposal, because rounding can reorder or replace near-equal scores.

    All cells whose anchor touches the image border have the same features, so any of them stands for the others.
    """
    _, inside = anchors()
    rows = {(cell if inside[cell] else -1): row for row, cell in enumerate(order)}
    pairs = [
        (expected_row, rows[cell if inside[cell] else -1])
        for expected_row, cell in enumerate(expected_order)
        if (cell if inside[cell] else -1) in rows
    ]
    # One replaced proposal per hundred is a tie at rank 300. More means the graphs score proposals differently.
    if len(pairs) < 0.99 * len(expected_order):
        raise ValueError(f"PyTorch and ONNX share only {len(pairs)} of {len(expected_order)} selected proposals")
    return np.array(pairs).T
