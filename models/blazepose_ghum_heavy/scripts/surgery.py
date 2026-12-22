"""Replace BlazePose GHUM Heavy's channel Pads with 1x1 convolutions, and keep every output of the model.

Model Compiler 3.0.1.0 cannot place a Pad that appends channels on the MLA ("Pad mode must be constant and pad
width must be 0"): with the three Pads it splits the model into 7 MLA and APU segments, with the rewrite into 1.
A 1x1 convolution by an identity matrix over zero rows computes the same tensor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from model_utils.onnx_graph import finalize_graph, prune, shapes
from onnx import helper, numpy_helper

INPUT = "input_1"
INPUT_SHAPE = [1, 256, 256, 3]
# Landmarks, pose probability, segmentation logits, heatmap logits and world landmarks, in the TFLite's order.
OUTPUT_SHAPES = {
    "Identity": [1, 195],
    "Identity_1": [1, 1],
    "Identity_2": [1, 256, 256, 1],
    "Identity_3": [1, 64, 64, 39],
    "Identity_4": [1, 117],
}
OUTPUTS = list(OUTPUT_SHAPES)
# Three Pads append zero channels to a MaxPool output.
CHANNEL_PADS = tuple(f"model_1/model/channel_padding{suffix}/Pad" for suffix in ("", "_1", "_2"))
SEEDS = range(123, 129)
TOLERANCE = 1e-5


def _require(condition, message):
    if not condition:
        raise ValueError(f"Unsupported BlazePose graph: {message}")


def _appended_channels(pads: np.ndarray) -> int:
    """The zero channels a Pad appends to an NCHW tensor, or 0 when it pads anything else."""
    pads = pads.tolist()
    return pads[5] if len(pads) == 8 and pads[5] > 0 and not any(pads[:5] + pads[6:]) else 0


def _replace_channel_pads(model: onnx.ModelProto) -> None:
    """Replace each channel Pad with a 1x1 convolution whose weight is an identity matrix over zero rows."""
    initializers = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    value_shapes = shapes([*inferred.graph.input, *inferred.graph.value_info])
    found = {node.output[0] for node in model.graph.node if node.output}
    _require(set(CHANNEL_PADS) <= found, f"lacks {sorted(set(CHANNEL_PADS) - found)}")
    for node in model.graph.node:
        if not node.output or node.output[0] not in CHANNEL_PADS:
            continue
        name = node.output[0]
        pads = node.input[1] if len(node.input) > 1 else ""
        _require(node.op_type == "Pad" and pads in initializers, f"{name} is not a Pad with constant pads")
        appended = _appended_channels(initializers[pads])
        _require(appended > 0, f"{name} does not append channels")
        constant = all(attribute.name == "mode" and attribute.s == b"constant" for attribute in node.attribute)
        _require(len(node.input) == 2 and constant, f"{name} does not pad with zeros")
        channels = value_shapes[node.input[0]][1]
        weight = np.zeros((channels + appended, channels, 1, 1), np.float32)
        weight[np.arange(channels), np.arange(channels)] = 1
        weight_name = f"{name}/identity_weight"
        model.graph.initializer.append(numpy_helper.from_array(weight, weight_name))
        node.CopyFrom(
            helper.make_node(
                "Conv", [node.input[0], weight_name], list(node.output), name=node.name, kernel_shape=[1, 1]
            )
        )


def validate_rewrite(source: Path, prepared: Path) -> None:
    """Require the prepared graph to reproduce every output of the export in ONNX Runtime."""
    import onnxruntime as ort

    reference = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    candidate = ort.InferenceSession(str(prepared), providers=["CPUExecutionProvider"])
    for seed in SEEDS:
        sample = np.random.RandomState(seed).uniform(0, 1, INPUT_SHAPE).astype(np.float32)
        expected = reference.run(OUTPUTS, {INPUT: sample})
        actual = candidate.run(OUTPUTS, {INPUT: sample})
        for name, expected_value, actual_value in zip(OUTPUTS, expected, actual, strict=True):
            error = float(np.max(np.abs(actual_value - expected_value)))
            if not np.isfinite(actual_value).all() or error > TOLERANCE:
                raise RuntimeError(f"prepared output {name} differs from the export by {error} (seed {seed})")


def prepare_model(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    model = onnx.load(source)
    onnx.checker.check_model(model)
    _require(shapes(model.graph.input) == {INPUT: INPUT_SHAPE}, f"inputs {shapes(model.graph.input)}")
    _require(shapes(model.graph.output) == OUTPUT_SHAPES, f"outputs {shapes(model.graph.output)}")

    _replace_channel_pads(model)
    prune(model)
    model = finalize_graph(model)

    path = output_dir / "blazepose_ghum_heavy.onnx"
    onnx.save(model, path)
    validate_rewrite(source, path)
    return path
