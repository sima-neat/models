"""Export YOLO26x-seg from its Ultralytics checkpoint, cut it at its raw heads and prototypes with surgery.py, and
check the converted ONNX against PyTorch.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/yolo26x_seg default build/yolo26x_seg/onnx

It writes build/yolo26x_seg/onnx/model.onnx and prints

    Synthetic-input PyTorch/ONNX head check passed with seeds 123-132: .../build/yolo26x_seg/onnx/model.onnx
"""

import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
import onnxruntime as ort
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from onnxsim import simplify
from surgery import INPUT, INPUT_SHAPE, OUTPUTS, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "yolo26x-seg.pt"
EXPORTER = "8.4.0"
IMAGE_SIZE = 640
QUERY_COUNT = 300
MASK_CHANNELS = 32
# The export's interface, before surgery.py cuts it at the raw heads and prototypes.
INTERFACE = {
    "images": [1, 3, IMAGE_SIZE, IMAGE_SIZE],
    "output0": [1, QUERY_COUNT, 6 + MASK_CHANNELS],
    "output1": [1, MASK_CHANNELS, IMAGE_SIZE // 4, IMAGE_SIZE // 4],
}
SEEDS = range(123, 133)


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix="yolo26x-seg-") as temporary:
        segmenter = load_segmenter(source, Path(temporary))
        export = export_segmenter(segmenter)

        # The conversion output is the export cut at its raw heads and prototypes: the graph compile.py compiles.
        cut_graph = prepare_model(export, Path(temporary) / "graphs")
        compare_graph_with_pytorch(segmenter, cut_graph)
        shutil.move(cut_graph, output_graph)

    print(f"Synthetic-input PyTorch/ONNX head check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}: {output_graph}")

    return output_graph


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


def validate_source(source):
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", CHECKPOINT):
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared}")


def validate_export(path):
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)

    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(INTERFACE):
        raise ValueError("Expected input images and outputs output0 and output1")

    for value in values:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != INTERFACE[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}")

    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def fold_constants(path):
    model, valid = simplify(
        onnx.load(path),
        perform_optimization=False,
        overwrite_input_shapes={"images": INTERFACE["images"]},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded YOLO26 export")

    onnx.save(model, path)


def compare_heads(expected, actual, proto):
    """Compare Ultralytics' one-to-one heads, each with the converted ONNX's three levels joined, and the prototypes."""
    outputs = {
        key: np.concatenate([value.reshape(1, value.shape[1], -1) for value in levels], axis=2)
        for key, levels in zip(("boxes", "scores", "mask_coefficient"), (actual[0:3], actual[3:6], actual[6:9]))
    }
    outputs["proto"] = proto

    for key, value in outputs.items():
        reference = expected[key].numpy()
        if value.shape != reference.shape or not np.isfinite(value).all():
            raise ValueError(f"Unexpected or non-finite {key}: {value.shape} vs {reference.shape}")

        np.testing.assert_allclose(value, reference, rtol=1e-3, atol=1e-3, err_msg=key)


def load_segmenter(source, directory):
    """Load a private copy of the checkpoint in directory with the pinned Ultralytics, offline."""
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


def export_segmenter(segmenter):
    """Export the segmenter to ONNX beside its checkpoint, fold its constants, and check the export's interface."""
    export = Path(
        segmenter.export(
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
    )

    fold_constants(export)
    validate_export(export)

    return export


def compare_graph_with_pytorch(segmenter, graph):
    """Compare the cut graph's nine raw heads and prototypes with Ultralytics' one-to-one outputs on each seed."""
    import torch

    reference = segmenter.model.cpu().eval()
    # Segment then returns its raw one-to-one heads and prototypes instead of the selected detections.
    reference.model[-1].export = False

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])

    for seed in SEEDS:
        sample = np.random.RandomState(seed).uniform(0, 1, INPUT_SHAPE).astype(np.float32)
        with torch.inference_mode():
            expected = reference(torch.from_numpy(sample))[1]["one2one"]
        *actual, proto = session.run(OUTPUTS, {INPUT: sample})
        compare_heads(expected, actual, proto)


if __name__ == "__main__":
    main()
