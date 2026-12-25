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

MODEL_DIR = Path(__file__).resolve().parents[1]
SOURCE_GRAPH = "fasterrcnn_resnet50_fpn_v2_Opset18.onnx"
SEED = 1
# Float32 sums in another order. The values compared reach about 20.
TOLERANCE = 1e-4


def convert(source, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_graphs = [output_dir / name for name in conversion_outputs(MODEL_DIR)]

    with tempfile.TemporaryDirectory(prefix="faster_rcnn_resnet50_fpn_v2-") as temporary:
        backbone, box_head = surgery.prepare_model(source, Path(temporary) / "graphs")

        model = onnx.load(source)
        differences = {
            "backbone": compare_backbone(model, backbone, Path(temporary)),
            "box head": compare_box_head(model, box_head, Path(temporary)),
        }

        output_dir.mkdir(parents=True)
        for graph, output_graph in zip((backbone, box_head), output_graphs, strict=True):
            shutil.move(graph, output_graph)

    largest = ", ".join(f"{name} {value:.1e}" for name, value in differences.items())
    print(f"Synthetic-input check against the source ONNX passed, largest difference {largest}: {output_dir}")

    return output_graphs


def validate_source(source):
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", SOURCE_GRAPH):
        raise ValueError(f"Expected the ONNX Model Zoo file {SOURCE_GRAPH}, model.yaml declares {declared}")


def compare_backbone(model, backbone, work):
    """Compare every map with the source's own network on one image, after undoing the join and the gains."""
    reference = work / "source_backbone.onnx"
    onnx.save(surgery.cut_backbone(model), reference)

    image = {surgery.IMAGE: synthetic_input(SEED, surgery.INPUT_SHAPE)}
    expected = open_session(reference).run(None, image)
    (cells,) = open_session(backbone).run(None, image)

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


def compare_box_head(model, box_head, work):
    """Compare every region's outputs with the source's per-region network on the same pooled maps."""
    reference = work / "source_box_head.onnx"
    onnx.save(surgery.cut_box_head(model, surgery.REGIONS), reference)

    regions = synthetic_input(SEED, (surgery.REGIONS, surgery.CHANNELS, surgery.POOL, surgery.POOL))
    expected = open_session(reference).run(None, {surgery.SOURCE_REGIONS: regions})

    pitch = surgery.PITCH
    grid = np.zeros(surgery.GRID_SHAPE, np.float32)
    for index, region in enumerate(regions):
        row, column = divmod(index, surgery.GRID_COLUMNS)
        grid[0, :, row * pitch : row * pitch + surgery.POOL, column * pitch : column * pitch + surgery.POOL] = region
    outputs = open_session(box_head).run(None, {surgery.REGION_GRID: grid})

    return largest_difference(expected, [output.reshape(output.shape[1], -1).T for output in outputs])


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
