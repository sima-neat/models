"""Rebuild RT-DETRv2 R50vd-m as a backbone and a decoder that run on the MLA, and export both to ONNX for convert.py.

components.py holds the two networks. The CPU selects the decoder's queries between them and adds the last box offsets.
"""

import math

from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import validate_export

MODEL_ID = "rt_detr_v2_r50vd_m"
IMAGE_SIZE = 640
# The side of each feature map, at strides 8, 16 and 32. The backbone proposes one box per map cell.
MAP_SIDES = (80, 40, 20)
PROPOSALS = sum(side * side for side in MAP_SIDES)
QUERY_COUNT = 300
WIDTH = 256
CLASSES = 80
# The reference implementation clamps a box to [1e-5, 1 - 1e-5] before it inverts the sigmoid.
REFERENCE_BOUND = -math.log(1e-5)
INPUT_SHAPE = (1, 3, IMAGE_SIZE, IMAGE_SIZE)
FEATURES = {f"features_{side}": (1, WIDTH, side, side) for side in MAP_SIDES}
BACKBONE_OUTPUTS = {**FEATURES, "scores": (1, PROPOSALS), "offsets": (1, PROPOSALS, 4)}
DECODER_INPUTS = {**FEATURES, "selected": (1, QUERY_COUNT, WIDTH), "references": (1, QUERY_COUNT, 4)}
DECODER_OUTPUTS = {
    "last_references": (1, QUERY_COUNT, 4),
    "last_offsets": (1, QUERY_COUNT, 4),
    "logits": (1, QUERY_COUNT, CLASSES),
}


def prepare_model(detector, destination):
    """Write the two component graphs of a loaded detector."""
    import torch
    from components import Backbone, Decoder

    destination.mkdir(parents=True, exist_ok=False)
    graphs = []
    with torch.inference_mode():
        for name, component, inputs, outputs in (
            ("backbone", Backbone(detector, MAP_SIDES), {"input": INPUT_SHAPE}, BACKBONE_OUTPUTS),
            ("decoder", Decoder(detector, MAP_SIDES, REFERENCE_BOUND), DECODER_INPUTS, DECODER_OUTPUTS),
        ):
            path = destination / f"{name}.onnx"
            torch.onnx.export(
                component.eval(),
                tuple(torch.zeros(shape) for shape in inputs.values()),
                str(path),
                input_names=list(inputs),
                output_names=list(outputs),
                opset_version=onnx_opset_version(),
                do_constant_folding=True,
                dynamo=False,
            )
            validate_export(path, inputs, outputs, forbidden_ops=("Shape", "If", "Loop"))
            graphs.append(path)

    return tuple(graphs)
