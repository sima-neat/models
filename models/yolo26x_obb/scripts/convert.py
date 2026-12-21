"""Export YOLO26x-obb from Ultralytics, cut it at its raw heads with surgery.py, and check against PyTorch.

See docs/getting-started.md for environment setup and commands.
"""

import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import fold_constants, open_session, validate_export
from surgery import IMAGE_SIZE, INPUT, INPUT_SHAPE, OUTPUTS, SOURCE_OUTPUT_SHAPES, prepare_model
from utils.convert_helpers import compare_heads

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "yolo26x-obb.pt"
EXPORTER = "8.4.0"
# Random images in [0, 1], and how far each raw head may be from PyTorch on them.
SEEDS = range(123, 133)
RTOL, ATOL = 1e-3, 1e-3


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix="yolo26x-obb-") as temporary:
        work = Path(temporary)
        detector = load_model(source, work)

        export = export_model(detector)
        fold_constants(export, {INPUT: INPUT_SHAPE})
        validate_export(export, {INPUT: INPUT_SHAPE}, SOURCE_OUTPUT_SHAPES)

        # compile.py compiles the graph cut at its raw heads, so that graph is the one checked and published.
        cut_graph = prepare_model(export, work / "graphs")
        compare_outputs(detector, cut_graph)
        shutil.move(cut_graph, output_graph)

    print(f"Synthetic-input PyTorch/ONNX head check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}: {output_graph}")

    return output_graph


def validate_source(source):
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", CHECKPOINT):
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared}")


def load_model(source, directory):
    # Ultralytics must not install packages or reach the network, and keeps its settings here.
    os.environ.update({"YOLO_AUTOINSTALL": "False", "YOLO_OFFLINE": "True", "YOLO_CONFIG_DIR": str(directory)})
    import ultralytics
    from ultralytics import YOLO

    if ultralytics.__version__ != EXPORTER:
        raise RuntimeError(f"Expected Ultralytics {EXPORTER}, found {ultralytics.__version__}")

    # The exporter writes next to the checkpoint, so it gets a private copy.
    checkpoint = directory / CHECKPOINT
    shutil.copyfile(source, checkpoint)

    return YOLO(str(checkpoint))


def export_model(detector):
    export = detector.export(
        format="onnx",
        imgsz=IMAGE_SIZE,
        batch=1,
        device="cpu",
        opset=onnx_opset_version(),
        half=False,
        dynamic=False,
        simplify=False,
        nms=False,
    )

    return Path(export)


def compare_outputs(detector, graph):
    import torch

    reference = detector.model.cpu().eval()
    # OBB then returns its raw one-to-one boxes, scores and angles instead of the selected detections.
    reference.model[-1].export = False

    session = open_session(graph)

    for seed in SEEDS:
        sample = np.random.RandomState(seed).uniform(0, 1, INPUT_SHAPE).astype(np.float32)
        with torch.inference_mode():
            expected = reference(torch.from_numpy(sample))[1]["one2one"]

        actual = session.run(OUTPUTS, {INPUT: sample})
        compare_heads(expected, actual, rtol=RTOL, atol=ATOL)


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
