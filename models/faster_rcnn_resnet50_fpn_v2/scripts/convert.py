"""Cut the pinned Faster R-CNN ONNX into its backbone and box head with surgery.py, and check both in ONNX Runtime.

See docs/getting-started.md for environment setup and conversion commands.
"""

import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
import surgery
from model_registry.conversion import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session, synthetic_input
from onnx import TensorProto, helper

MODEL_DIR = Path(__file__).resolve().parents[1]
SOURCE_GRAPH = "fasterrcnn_resnet50_fpn_v2_Opset18.onnx"
SEED = 1
# The source's tensors that the published graphs must reproduce. They are named apart from surgery.py's cuts, so that a
# cut at the wrong tensor fails the comparison.
PADDED_IMAGE = "/transform/Concat_8_output_0"
PROPOSAL_HEAD = ("/rpn/head/cls_logits{}/Conv_output_0", "/rpn/head/bbox_pred{}/Conv_output_0")
LEVEL_SUFFIXES = ("", "_1", "_2", "_3", "_4")
REGIONS = "/roi_heads/box_roi_pool/ScatterElements_3_output_0"
PREDICTIONS = tuple(f"/roi_heads/box_predictor/{name}/Gemm_output_0" for name in ("cls_score", "bbox_pred"))
# Float32 sums in another order. The values compared reach about 20.
TOLERANCE = 1e-4


def convert(source, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_graphs = [output_dir / name for name in conversion_outputs(MODEL_DIR)]

    with tempfile.TemporaryDirectory(prefix="faster_rcnn_resnet50_fpn_v2-") as temporary:
        backbone, box_head = surgery.prepare_model(source, Path(temporary) / "graphs")

        image = synthetic_input(SEED, surgery.INPUT_SHAPE)
        maps, regions, predictions = run_source(onnx.load(source), image, Path(temporary))
        differences = {
            "backbone": compare_backbone(backbone, image, maps),
            "box head": compare_box_head(box_head, regions, predictions),
        }

        output_dir.mkdir(parents=True)
        for graph, output_graph in zip((backbone, box_head), output_graphs, strict=True):
            shutil.move(graph, output_graph)

    largest = ", ".join(f"{name} {value:.1e}" for name, value in differences.items())
    print(f"One synthetic image through the complete source ONNX matches, largest difference {largest}: {output_dir}")

    return output_graphs


def validate_source(source):
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", SOURCE_GRAPH):
        raise ValueError(f"Expected the ONNX Model Zoo file {SOURCE_GRAPH}, model.yaml declares {declared}")


def run_source(model, image, work):
    """Run the complete detector on one padded image, and return its level maps, pooled regions and predictions."""
    graph = model.graph
    features = [node.input[0] for node in graph.node if node.op_type == "RoiAlign"]
    heads = [name.format(suffix) for name in PROPOSAL_HEAD for suffix in LEVEL_SUFFIXES]
    names = [*features, *heads, REGIONS, *PREDICTIONS]

    # The image enters after the resize, whose output size the export fixed at 800x800.
    for node in graph.node:
        node.input[:] = ["padded_image" if name == PADDED_IMAGE else name for name in node.input]
    unused = {}
    for item in graph.input:
        shape = [size.dim_value for size in item.type.tensor_type.shape.dim]
        unused[item.name] = np.zeros(shape, np.float32)
    graph.input.append(helper.make_tensor_value_info("padded_image", TensorProto.FLOAT, image.shape))
    graph.output.extend(helper.make_tensor_value_info(name, TensorProto.FLOAT, None) for name in names)
    # The export's recorded shapes are those of its 224x224 trace.
    graph.ClearField("value_info")
    path = work / "source.onnx"
    onnx.save(model, path)

    values = open_session(path).run(names, {**unused, "padded_image": image})

    return values[:-3], values[-3], values[-2:]


def compare_backbone(backbone, image, expected):
    """Compare every map with the source's, after undoing the join and the gains."""
    (cells,) = open_session(backbone).run(None, {surgery.IMAGE: image})

    features, objectness, deltas = np.split(cells, [surgery.CHANNELS, surgery.CHANNELS + surgery.ANCHORS], axis=1)
    offsets = np.cumsum([rows * columns for rows, columns in surgery.LEVEL_SIZES])[:-1]
    actual = [
        *np.split(features, offsets, axis=3)[:4],
        *np.split(objectness * surgery.OBJECTNESS_GAIN, offsets, axis=3),
        *np.split(deltas * surgery.DELTA_GAIN, offsets, axis=3),
    ]

    return largest_difference(
        expected, [values.reshape(want.shape) for want, values in zip(expected, actual, strict=True)]
    )


def compare_box_head(box_head, regions, expected):
    """Compare the outputs of the source's first regions, which fill the grid or leave its last cells empty."""
    count = min(len(regions), surgery.REGIONS)
    if not count:
        raise ValueError("The source detector proposed no regions to compare")

    pitch = surgery.PITCH
    grid = np.zeros(surgery.GRID_SHAPE, np.float32)
    for index, region in enumerate(regions[:count]):
        row, column = divmod(index, surgery.GRID_COLUMNS)
        grid[0, :, row * pitch : row * pitch + surgery.POOL, column * pitch : column * pitch + surgery.POOL] = region
    outputs = open_session(box_head).run(None, {surgery.REGION_GRID: grid})

    return largest_difference(
        [values[:count] for values in expected], [output.reshape(output.shape[1], -1).T[:count] for output in outputs]
    )


def largest_difference(expected, actual):
    for want, values in zip(expected, actual, strict=True):
        np.testing.assert_allclose(values, want, rtol=0, atol=TOLERANCE)

    return max(float(np.abs(values - want).max()) for want, values in zip(expected, actual, strict=True))


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
