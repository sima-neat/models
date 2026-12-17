"""Export YOLO11n-obb from its Ultralytics checkpoint, cut it at its raw heads with surgery.py, and check the
converted ONNX against PyTorch."""

import argparse
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model
from surgery import INPUT, INPUT_SHAPE, OUTPUTS, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "yolo11n-obb.pt"
EXPORTER = "8.4.0"
IMAGE_SIZE = 1024
CLASS_COUNT = 15
ANCHOR_COUNT = sum((IMAGE_SIZE // stride) ** 2 for stride in (8, 16, 32))
# The export's interface, before surgery.py cuts it at the raw heads.
INTERFACE = {"images": [1, 3, IMAGE_SIZE, IMAGE_SIZE], "output0": [1, 4 + CLASS_COUNT + 1, ANCHOR_COUNT]}
# Ultralytics' names for the DFL box logits, class logits and angles, in the order of surgery.py's outputs.
HEAD_ROLES = ("boxes", "scores", "angle")
SEEDS = range(123, 133)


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
        raise ValueError("Expected input images and output output0")
    for value in values:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != INTERFACE[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def fold_constants(path):
    from onnxsim import simplify

    model, valid = simplify(
        onnx.load(path),
        perform_optimization=False,
        overwrite_input_shapes={"images": INTERFACE["images"]},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded YOLO11 OBB export")
    onnx.save(model, path)


def decoded_angle(logits):
    """Ultralytics' OBB angle in radians from its raw logit: (sigmoid(logit) - 1/4) * pi."""
    return (1 / (1 + np.exp(-logits)) - 0.25) * np.pi


def compare_heads(expected, actual):
    """Compare Ultralytics' raw box and class logits and its decoded angles with the converted ONNX's three levels
    joined per role. The ONNX keeps the raw angle logits, so the comparison decodes them as Ultralytics does."""
    for key, levels in zip(HEAD_ROLES, (actual[0:3], actual[3:6], actual[6:9])):
        joined = np.concatenate([value.reshape(1, value.shape[1], -1) for value in levels], axis=2)
        if key == "angle":
            joined = decoded_angle(joined)
        reference = expected[key].numpy()
        if joined.shape != reference.shape or not np.isfinite(joined).all():
            raise ValueError(f"Unexpected or non-finite {key}: {joined.shape} vs {reference.shape}")
        np.testing.assert_allclose(joined, reference, rtol=1e-3, atol=1e-3, err_msg=key)


def load_estimator(source, directory):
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


def export_estimator(estimator):
    """Export the estimator to ONNX beside its checkpoint, fold its constants, and check the export's interface."""
    export = Path(
        estimator.export(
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


def compare_graph_with_pytorch(estimator, graph):
    """Compare the nine raw heads of the cut graph with Ultralytics' box and class logits and angles on each seed."""
    import onnxruntime as ort
    import torch

    reference = estimator.model.cpu().eval()
    # OBB also returns its box and class logits and decoded angles for the head comparison.
    reference.model[-1].export = False
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
    for seed in SEEDS:
        sample = np.random.RandomState(seed).uniform(0, 1, INPUT_SHAPE).astype(np.float32)
        with torch.inference_mode():
            expected = reference(torch.from_numpy(sample))[1]
        compare_heads(expected, session.run(OUTPUTS, {INPUT: sample}))


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix="yolo11n-obb-") as temporary:
        estimator = load_estimator(source, Path(temporary))
        export = export_estimator(estimator)
        # The conversion output is the export cut at its raw heads, which is the graph compile.py compiles.
        cut_graph = prepare_model(export, Path(temporary) / "graphs")
        compare_graph_with_pytorch(estimator, cut_graph)
        shutil.move(cut_graph, output_graph)
    print(f"Synthetic-input PyTorch/ONNX head check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}: {output_graph}")
    return output_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion", default="default", help="conversion entry in model.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    conversions = load_and_validate_model(MODEL_DIR).get("conversion", {})
    if args.conversion not in conversions:
        parser.error(f"unknown conversion {args.conversion!r}; model.yaml declares: {', '.join(sorted(conversions))}")
    source = conversions[args.conversion]["source"]
    validate_source(source)
    path, *_ = Fetcher().fetch_source(source)
    convert(path, args.output_dir.resolve())


if __name__ == "__main__":
    main()
