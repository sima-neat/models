"""Rewrite EfficientSAM3 for the MLA, reduce its image grid and export its two components for convert.py.

image_encoder.py, text_encoder.py and image_model.py rebuild the upstream forward pass from its weights, with the
attention layout of layers.py. This module holds the component interfaces, the image grid and the functions that
replace operators that need calibration in a BF16 build.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import onnx
from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import finalize_graph, fold_constants

IMAGE_SIZE = 1008
CONTEXT, VOCABULARY, FEATURES = 16, 49408, 256
QUERIES = 200
# Upstream resamples the image features to 72x72 tokens. A 48x48 grid has 2.25 times fewer tokens and returns
# 192x192 instead of 288x288 masks. It changes predictions, so convert.py compares the rewrites at 72 first.
# FP32 COCO box and mask AP in percent, on the 100 seeded val2017 images accuracy.py scores and on the 100 lowest IDs:
#                                         seeded          lowest IDs
#   released text encoder, 72x72       16.83 / 13.87    21.87 / 17.84
#   SAM 3's text encoder, 72x72        17.15 / 14.01    20.23 / 16.30
#   SAM 3's text encoder, 48x48        16.24 / 14.04    18.62 / 16.47
UPSTREAM_GRID, GRID = 72, 48
MASK_SIZE = 4 * GRID

COMPONENTS = ("text_encoder", "image_model")
GRAPHS = {component: f"{component}.onnx" for component in COMPONENTS}
# The CLIP tokenizer, which convert.py publishes beside the graphs and the package ships.
TOKENIZER_FILE = "tokenizer.json"
INPUTS = {
    "text_encoder": {"token_one_hot": (1, CONTEXT, VOCABULARY)},
    # Rows 0-15 of text hold the text features, and row 16 marks the prompt's tokens.
    "image_model": {"pixel_values": (1, 3, IMAGE_SIZE, IMAGE_SIZE), "text": (1, CONTEXT + 1, FEATURES)},
}
OUTPUTS = {
    "text_encoder": {"text_features": (1, CONTEXT, FEATURES)},
    # Each detection row holds x1, y1, x2, y2 in input pixels, the score and a zero.
    "image_model": {"detections": (1, QUERIES, 6), "mask_logits": (1, QUERIES, MASK_SIZE, MASK_SIZE)},
}

# Near-minimax float64 fits, evaluated by Horner's rule, lowest power first.
# With t = angle - pi: sin(angle) = t * SIN(t^2) and cos(angle) = COS(t^2), for angles in [0, 2*pi].
SIN = (
    -0.9999999992796773,
    0.16666665931858382,
    -0.008333321350174647,
    0.00019840536491520168,
    -2.7535897092468157e-06,
    2.4729237242536458e-08,
    -1.361453851749336e-10,
)
COS = (
    -0.9999999963716656,
    0.499999998694325,
    -0.04166666312537827,
    0.0013888859079996924,
    -2.4800407827067865e-05,
    2.753229457456087e-07,
    -2.0583100355451864e-09,
    9.658306828471712e-12,
)
# log(x) for x in [1, 16] is about LOG(2x/15 - 17/15), which three Newton steps refine.
LOG = (
    2.1492067526874274,
    0.9237985730862641,
    -0.587449189721419,
    -0.047279953972127316,
    0.5108554787988003,
    0.498664101231361,
    -0.6863134993307177,
)
LOG_DOMAIN = (1.0, 16.0)
# 1/sqrt(x) for x in [1e-5, 1e3] is within 9.3% of the sum of a * exp(-c * x), which three Newton steps refine. Six
# terms leave 15%, and three steps then end above 5e-6.
RECIPROCAL_SQRT = (
    (0.0830036, 0.00106198),
    (0.247328, 0.0257636),
    (1.04519, 0.416177),
    (3.92764, 6.68464),
    (16.7915, 107.362),
    (63.1778, 1724.32),
    (267.581, 27706.1),
)
RECIPROCAL_SQRT_DOMAIN = (1e-5, 1e3)
# c * x reaches 3e7. A term is nothing beside the others long before this exponent, which keeps Exp's input small.
# The exponents are never positive. The compiler accepts only a Clip that has both bounds.
EXPONENT_DOMAIN = (-80.0, 0.0)
NEWTON_STEPS = 3


def prepare_model(state: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    """Export both components at the reduced grid and return their files by component."""
    from image_model import ImageModel
    from text_encoder import TextEncoder

    output_dir.mkdir(parents=True, exist_ok=True)
    modules = {"text_encoder": TextEncoder, "image_model": ImageModel}

    return {
        component: export_component(modules[component](state), component, output_dir / GRAPHS[component])
        for component in COMPONENTS
    }


def export_component(module: Any, component: str, path: Path) -> Path:
    import torch

    inputs = INPUTS[component]
    with torch.inference_mode():
        torch.onnx.export(
            module,
            tuple(torch.zeros(shape) for shape in inputs.values()),
            str(path),
            input_names=list(inputs),
            output_names=list(OUTPUTS[component]),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )

    fold_constants(path, inputs)
    onnx.save(finalize_graph(onnx.load(path)), path)

    return path


def position_encoding(grid: int) -> Any:
    """Return SAM 3's normalized sine encoding [1, 256, grid, grid], computed for this grid, not resampled."""
    import torch

    coordinates = torch.arange(1, grid + 1, dtype=torch.float32)
    coordinates = coordinates / (coordinates[-1] + 1e-6) * (2 * math.pi)
    dimension = torch.arange(128, dtype=torch.float32)
    frequency = 10000 ** (2 * (dimension // 2) / 128)

    phase = coordinates[:, None] / frequency
    encoded = torch.stack((phase[:, 0::2].sin(), phase[:, 1::2].cos()), dim=2).flatten(1)
    y = encoded[:, None, :].expand(grid, grid, 128)
    x = encoded[None, :, :].expand(grid, grid, 128)

    return torch.cat((y, x), dim=2).permute(2, 0, 1)[None].contiguous()


# Sin, Cos, Log, Sqrt, Reciprocal and a division by a tensor need calibration images even in a BF16 build. The functions
# below use only operators that need none, such as Mul, Add and Exp. They remove the calibration, not rounding: BF16
# arithmetic leaves up to 0.03 of error in a sine or cosine, 0.02 in a logarithm and 0.7% in a reciprocal square root.


def sin_cos(angle: Any) -> tuple[Any, Any]:
    """Return sin and cos of a tensor of angles in [0, 2*pi]."""
    t = angle.clamp(0.0, 2 * math.pi) - math.pi
    squared = t * t

    return t * _horner(SIN, squared), _horner(COS, squared)


def log(x: Any) -> Any:
    """Return the natural logarithm of a tensor with values in LOG_DOMAIN."""
    x = x.clamp(*LOG_DOMAIN)
    y = _horner(LOG, x * (2 / 15) - 17 / 15)
    for _ in range(NEWTON_STEPS):
        y = y - 1 + x * (-y).exp()

    return y


def reciprocal_sqrt(x: Any) -> Any:
    """Return 1/sqrt(x) for a tensor with values in RECIPROCAL_SQRT_DOMAIN."""
    y = sum(a * (x * -c).clamp(*EXPONENT_DOMAIN).exp() for a, c in RECIPROCAL_SQRT)
    for _ in range(NEWTON_STEPS):
        y = y * (1.5 - 0.5 * x * y * y)

    return y


def _horner(coefficients: tuple[float, ...], x: Any) -> Any:
    value = x * coefficients[-1] + coefficients[-2]
    for coefficient in reversed(coefficients[:-2]):
        value = value * x + coefficient

    return value
