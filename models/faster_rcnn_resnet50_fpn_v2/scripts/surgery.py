"""Cut torchvision's Faster R-CNN export into a fixed-size backbone and a tiled box head for convert.py.

The export runs the whole detector, with its image resizing, proposals, RoIAlign and NMS. Only its two convolutional
networks suit the MLA, so the steps between and after them move to the CPU, where inference.py runs them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from model_utils.onnx_graph import finalize_graph, fold_constants, prune, shapes
from onnx import TensorProto, helper, numpy_helper

# Torchvision resizes a landscape image to at most 800x1333 and pads it to a multiple of 32, which 800x1344 holds.
# A portrait image is letterboxed smaller. A 1344x1344 input fits both at 1.7 times the backbone's work, and on COCO
# val2017 the FP32 networks score 46.86 mAP there and 46.64 here, with 1,000 regions each.
INPUT_HEIGHT = 800
INPUT_WIDTH = 1344
STRIDES = (4, 8, 16, 32, 64)
LEVEL_SIZES = tuple((-(-INPUT_HEIGHT // stride), -(-INPUT_WIDTH // stride)) for stride in STRIDES)
CELLS = sum(rows * columns for rows, columns in LEVEL_SIZES)

CHANNELS = 256
ANCHORS = 3
CLASSES = 91
POOL = 7
# The regions the box head takes, laid out as a grid of cells with one empty pixel after each region's 7x7 map. The
# FP32 networks score 46.39 mAP with 300, 46.50 with 500 and 46.64 with 1,000, and the box head's work grows in step.
REGIONS = 300
GRID_ROWS = 25
GRID_COLUMNS = REGIONS // GRID_ROWS
PITCH = 8

# The features, objectness and box deltas share one output and so one INT8 scale. Dividing the last two by these
# factors, which inference.py multiplies back, brings them into the features' range.
OBJECTNESS_GAIN = 16
DELTA_GAIN = 2

IMAGE = "image"
BACKBONE_OUTPUT = "map_cells"
REGION_GRID = "regions"
INPUT_SHAPE = (1, 3, INPUT_HEIGHT, INPUT_WIDTH)
BACKBONE_SHAPE = (1, CHANNELS + 5 * ANCHORS, 1, CELLS)
GRID_SHAPE = (1, CHANNELS, GRID_ROWS * PITCH, GRID_COLUMNS * PITCH)
BOX_HEAD_OUTPUTS = {
    "class_logits": (1, CLASSES, GRID_ROWS, GRID_COLUMNS),
    "box_regression": (1, 4 * CLASSES, GRID_ROWS, GRID_COLUMNS),
}

# The export's tensors at the cuts.
SOURCE_IMAGE = "/transform/Concat_8_output_0"
SOURCE_FEATURES = tuple(f"/backbone/fpn/layer_blocks.{i}/layer_blocks.{i}.0/Conv_output_0" for i in range(4))
LEVEL_SUFFIXES = ("", "_1", "_2", "_3", "_4")
SOURCE_OBJECTNESS = tuple(f"/rpn/head/cls_logits{suffix}/Conv_output_0" for suffix in LEVEL_SUFFIXES)
SOURCE_DELTAS = tuple(f"/rpn/head/bbox_pred{suffix}/Conv_output_0" for suffix in LEVEL_SUFFIXES)
SOURCE_REGIONS = "/roi_heads/box_roi_pool/ScatterElements_3_output_0"
SOURCE_BOX_HEAD_OUTPUTS = (
    "/roi_heads/box_predictor/cls_score/Gemm_output_0",
    "/roi_heads/box_predictor/bbox_pred/Gemm_output_0",
)


def prepare_model(source: Path, destination: Path) -> tuple[Path, Path]:
    """Write the backbone and the box head, and return their paths."""
    destination.mkdir(parents=True, exist_ok=False)
    model = onnx.load(source)

    backbone_path = destination / "backbone.onnx"
    onnx.save(cut_backbone(model), backbone_path)
    fold_constants(backbone_path)
    backbone = onnx.load(backbone_path)
    divide_proposal_outputs(backbone)
    join_outputs(backbone)
    onnx.save(finalize_graph(backbone), backbone_path)

    box_head_path = destination / "box_head.onnx"
    onnx.save(finalize_graph(tile_box_head(cut_box_head(model, REGIONS))), box_head_path)

    return backbone_path, box_head_path


def cut_backbone(model: onnx.ModelProto) -> onnx.ModelProto:
    """Keep ResNet-50, the FPN and the region proposal head, from the padded image to the maps of every level."""
    outputs = {}
    for names, channels in ((SOURCE_FEATURES, CHANNELS), (SOURCE_OBJECTNESS, ANCHORS), (SOURCE_DELTAS, 4 * ANCHORS)):
        # P6 has no features, because the box head never pools from it.
        for name, size in zip(names, LEVEL_SIZES, strict=False):
            outputs[name] = (1, channels, *size)

    return cut(model, {SOURCE_IMAGE: INPUT_SHAPE}, outputs, {SOURCE_IMAGE: IMAGE})


def cut_box_head(model: onnx.ModelProto, regions: int) -> onnx.ModelProto:
    """Keep the per-region network, from each region's pooled 7x7 map to its class logits and box deltas."""
    outputs = dict(zip(SOURCE_BOX_HEAD_OUTPUTS, ((regions, CLASSES), (regions, 4 * CLASSES)), strict=True))

    return cut(model, {SOURCE_REGIONS: (regions, CHANNELS, POOL, POOL)}, outputs, {})


def cut(
    model: onnx.ModelProto,
    inputs: dict[str, tuple[int, ...]],
    outputs: dict[str, tuple[int, ...]],
    renamed: dict[str, str],
) -> onnx.ModelProto:
    """Return a copy of the graph between inputs and outputs, with the shapes given and some inputs renamed."""
    produced = {name for node in model.graph.node for name in node.output}
    missing = sorted({*inputs, *outputs} - produced)
    if missing:
        raise ValueError(f"The Faster R-CNN export has no tensors {missing}")

    part = onnx.ModelProto()
    part.CopyFrom(model)
    nodes = [node for node in part.graph.node if not set(node.output) & set(inputs)]
    for node in nodes:
        node.input[:] = [renamed.get(name, name) for name in node.input]

    # The export's recorded shapes are those of its 224x224 trace.
    for field in ("node", "input", "output", "value_info"):
        part.graph.ClearField(field)
    part.graph.node.extend(nodes)
    for name, shape in inputs.items():
        part.graph.input.append(helper.make_tensor_value_info(renamed.get(name, name), TensorProto.FLOAT, shape))
    for name, shape in outputs.items():
        part.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
    prune(part)

    return part


def divide_proposal_outputs(model: onnx.ModelProto) -> None:
    """Divide the objectness and box deltas by their gains inside the convolutions that produce them.

    Both gains are powers of two, so the smaller weights compute the same values without rounding. The levels share
    each convolution's weight and bias.
    """
    convolutions = {node.output[0]: node for node in model.graph.node if node.op_type == "Conv"}
    initializers = {item.name: item for item in model.graph.initializer}

    for outputs, gain in ((SOURCE_OBJECTNESS, OBJECTNESS_GAIN), (SOURCE_DELTAS, DELTA_GAIN)):
        weights = {name for output in outputs for name in convolutions[output].input[1:]}
        readers = [node.output[0] for node in model.graph.node if weights & set(node.input)]
        if sorted(readers) != sorted(outputs):
            raise ValueError(f"Expected only {outputs} to read {sorted(weights)}, got {readers}")

        for name in weights:
            values = numpy_helper.to_array(initializers[name]) / np.float32(gain)
            initializers[name].CopyFrom(numpy_helper.from_array(values, name))


def join_outputs(model: onnx.ModelProto) -> None:
    """Join the level maps into one output with a row of features, objectness and box deltas per map cell.

    One output always has its own section in the compiled ELF. With 14, the compiler may give some their own sections
    and pack the rest into one, a mix that Neat does not load.
    """
    graph = model.graph
    levels = []
    for index, (rows, columns) in enumerate(LEVEL_SIZES):
        if index < len(SOURCE_FEATURES):
            features = SOURCE_FEATURES[index]
        else:
            features = "p6_features"
            empty = np.zeros((1, CHANNELS, rows, columns), np.float32)
            graph.initializer.append(numpy_helper.from_array(empty, features))

        shape = f"level{index}_shape"
        flat = np.array([1, BACKBONE_SHAPE[1], 1, rows * columns], np.int64)
        graph.initializer.append(numpy_helper.from_array(flat, shape))

        maps = [features, SOURCE_OBJECTNESS[index], SOURCE_DELTAS[index]]
        graph.node.append(helper.make_node("Concat", maps, [f"level{index}_maps"], f"level{index}_maps", axis=1))
        graph.node.append(
            helper.make_node("Reshape", [f"level{index}_maps", shape], [f"level{index}_cells"], f"level{index}_cells")
        )
        levels.append(f"level{index}_cells")

    graph.node.append(helper.make_node("Concat", levels, [BACKBONE_OUTPUT], BACKBONE_OUTPUT, axis=3))
    graph.ClearField("output")
    graph.output.append(helper.make_tensor_value_info(BACKBONE_OUTPUT, TensorProto.FLOAT, BACKBONE_SHAPE))


def tile_box_head(model: onnx.ModelProto) -> onnx.ModelProto:
    """Rewrite the per-region network to run every region at once, as the cells of one image.

    The fully connected layers become convolutions that step from cell to cell. Each 3x3 convolution spreads into the
    gap after a region, so its output is masked back to zero there. The next convolution then sees at a region's edge
    the zeros that the region's own padding would hold.
    """
    initializers = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    convolutions = [node for node in model.graph.node if node.op_type == "Conv"]
    dense = [node for node in model.graph.node if node.op_type == "Gemm"]
    operators = [node.op_type for node in model.graph.node]
    if operators != ["Conv", "Relu"] * 4 + ["Flatten", "Gemm", "Relu", "Flatten", "Gemm", "Gemm"]:
        raise ValueError(f"Unexpected box head operators: {operators}")

    weights = [numpy_helper.from_array(gap_mask(), "gap_mask")]
    nodes = []

    def convolve(source: str, name: str, node: onnx.NodeProto, kernel: int, **attributes) -> None:
        weight, bias = (initializers[key] for key in node.input[1:])
        if weight.ndim == 2:
            weight = weight.reshape(len(weight), -1, kernel, kernel)
        weights.extend(
            [numpy_helper.from_array(weight, f"{name}_weight"), numpy_helper.from_array(bias, f"{name}_bias")]
        )
        inputs = [source, f"{name}_weight", f"{name}_bias"]
        nodes.append(helper.make_node("Conv", inputs, [name], name, kernel_shape=[kernel] * 2, **attributes))

    source = REGION_GRID
    for index, node in enumerate(convolutions):
        convolve(source, f"conv{index}", node, 3, pads=[1, 1, 1, 1])
        nodes.append(helper.make_node("Relu", [f"conv{index}"], [f"relu{index}"], f"relu{index}"))
        source = f"relu{index}"
        # The dense layer after the last convolution reads only the regions' own pixels.
        if index < len(convolutions) - 1:
            nodes.append(helper.make_node("Mul", [source, "gap_mask"], [f"masked{index}"], f"masked{index}"))
            source = f"masked{index}"

    hidden, *predictors = dense
    convolve(source, "dense", hidden, POOL, strides=[PITCH, PITCH])
    nodes.append(helper.make_node("Relu", ["dense"], ["dense_relu"], "dense_relu"))
    for name, node in zip(BOX_HEAD_OUTPUTS, predictors, strict=True):
        convolve("dense_relu", name, node, 1)

    graph = helper.make_graph(
        nodes,
        "faster_rcnn_box_head",
        [helper.make_tensor_value_info(REGION_GRID, TensorProto.FLOAT, GRID_SHAPE)],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name, shape in BOX_HEAD_OUTPUTS.items()],
        weights,
    )
    tiled = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    if shapes(tiled.graph.output) != {name: list(shape) for name, shape in BOX_HEAD_OUTPUTS.items()}:
        raise ValueError(f"Unexpected box head outputs: {shapes(tiled.graph.output)}")

    return tiled


def gap_mask() -> np.ndarray:
    """One on every region's 7x7 map and zero in the gaps, for all channels."""
    rows, columns = (np.arange(size) % PITCH < POOL for size in GRID_SHAPE[2:])

    return np.outer(rows, columns).astype(np.float32)[None, None]
