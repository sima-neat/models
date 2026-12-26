"""Provide convert.py with RT-DETRv2 R101vd's config check and its comparison of the two graphs with PyTorch."""

import json

import numpy as np
from calibration import anchors, decode_boxes, proposal_order, select_queries
from model_utils.onnx_graph import open_session
from surgery import CLASSES, DECODER_INPUTS, IMAGE_SIZE, MAP_SIDES, MODEL_ID, QUERY_COUNT, WIDTH

# What the checkpoint's config must declare: the widths, layers and sampling points of the R101vd edition, and the
# options components.py relies on.
CONFIG = {
    "model_type": "rt_detr_v2",
    "encoder_hidden_dim": 384,
    "encoder_layers": 1,
    "encode_proj_layers": [2],
    "encoder_activation_function": "gelu",
    "hidden_expansion": 1.0,
    "normalize_before": False,
    "d_model": WIDTH,
    "decoder_layers": 6,
    "decoder_attention_heads": 8,
    "decoder_n_points": 4,
    "decoder_method": "default",
    "num_feature_levels": len(MAP_SIDES),
    "feat_strides": [IMAGE_SIZE // side for side in MAP_SIDES],
    "num_queries": QUERY_COUNT,
    "eval_size": None,
    "anchor_image_size": None,
    "learn_initial_query": False,
    "with_box_refine": True,
}
PREPROCESSING = {
    "do_normalize": False,
    "do_pad": False,
    "do_rescale": True,
    "do_resize": True,
    "size": {"height": IMAGE_SIZE, "width": IMAGE_SIZE},
    "rescale_factor": 1 / 255,
}


def validate_config(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    for key, value in CONFIG.items():
        if config.get(key) != value:
            raise ValueError(f"{MODEL_ID}: config {key}={config.get(key)!r}, expected {value!r}")
    if set(config.get("id2label", {})) != {str(i) for i in range(CLASSES)}:
        raise ValueError("Expected the contiguous 80-class COCO label map")

    processor = json.loads((directory / "preprocessor_config.json").read_text(encoding="utf-8"))
    for key, value in PREPROCESSING.items():
        if processor.get(key) != value:
            raise ValueError(f"Unexpected preprocessing {key}: {processor.get(key)!r}, expected {value!r}")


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
