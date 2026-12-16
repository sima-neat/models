"""Export Megvii's original YOLOX-X forward pass, cut it at its nine raw heads with surgery.py, and check the
converted ONNX against PyTorch.

The checkpoint is a verified official release asset. Torch Hub supplies the original architecture
at a full upstream commit; no checkpoint is downloaded by Hub. Compiler-specific cuts belong to surgery.py.
"""

import argparse
import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model
from surgery import HEADS, INPUT, INPUT_SHAPE, OUTPUTS, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT = "yolox_x.pth"
MODEL = "yolox_x"
UPSTREAM = "Megvii-BaseDetection/YOLOX:419778480ab6ec0590e5d3831b3afb3b46ab2aa3"
IMAGE_SIZE = 640
CLASS_COUNT = 80
ANCHOR_COUNT = sum((IMAGE_SIZE // stride) ** 2 for stride in (8, 16, 32))
# The export's interface, before surgery.py cuts it at the raw heads.
INTERFACE = {"images": [1, 3, IMAGE_SIZE, IMAGE_SIZE], "predictions": [1, ANCHOR_COUNT, CLASS_COUNT + 5]}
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
        raise ValueError("Expected input images and output predictions")
    for value in values:
        tensor = value.type.tensor_type
        shape = [dimension.dim_value for dimension in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != INTERFACE[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion requires one self-contained ONNX file")


def compare_heads(expected, actual):
    """Compare each raw head of the official model with the converted ONNX's output of the same name."""
    for name, value in zip(OUTPUTS, actual):
        reference = expected[name]
        if value.shape != reference.shape or not np.isfinite(value).all():
            raise ValueError(f"Unexpected or non-finite {name}: {value.shape} vs {reference.shape}")
        np.testing.assert_allclose(value, reference, rtol=1e-3, atol=1e-3, err_msg=name)


def load_reference(source):
    """Load the original YOLOX architecture from Torch Hub with the official checkpoint's weights."""
    import torch

    reference = torch.hub.load(
        UPSTREAM, MODEL, pretrained=False, device="cpu", trust_repo=True, skip_validation=True
    ).eval()
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    reference.load_state_dict(checkpoint["model"], strict=True)
    reference.requires_grad_(False)
    return reference


def export_reference(reference, export):
    """Export the upstream eval forward to ONNX and check the export's interface."""
    import torch

    # The default eval forward decodes xywh and applies sigmoid, exactly as upstream inference does.
    sample = torch.zeros(INTERFACE["images"], dtype=torch.float32)
    with torch.inference_mode():
        torch.onnx.export(
            reference,
            sample,
            str(export),
            input_names=["images"],
            output_names=["predictions"],
            opset_version=onnx_opset_version(),
            dynamic_axes=None,
            do_constant_folding=True,
            dynamo=False,
        )
    validate_export(export)
    return export


def raw_heads(reference, sample):
    """Run the official model on sample and return the output of each prediction Conv, by surgery's output name."""
    import torch

    heads = {}
    # surgery.py names each head by its Conv weight; the Conv module is that weight's owner.
    hooks = [
        reference.get_submodule(weight.removesuffix(".weight")).register_forward_hook(
            lambda module, inputs, output, name=name: heads.__setitem__(name, output.numpy())
        )
        for name, weight in HEADS.items()
    ]
    try:
        with torch.inference_mode():
            reference(torch.from_numpy(sample))
    finally:
        for hook in hooks:
            hook.remove()
    return heads


def compare_graph_with_pytorch(reference, graph):
    """Compare the nine raw heads of the cut graph with the official model's prediction Convs on each seed."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
    for seed in SEEDS:
        sample = np.random.RandomState(seed).uniform(0, 255, INPUT_SHAPE).astype(np.float32)
        compare_heads(raw_heads(reference, sample), session.run(OUTPUTS, {INPUT: sample}))


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)
    reference = load_reference(source)
    with tempfile.TemporaryDirectory(prefix=f"{MODEL}-") as temporary:
        export = export_reference(reference, Path(temporary) / "export.onnx")
        # The conversion output is the export cut at its raw heads, which is the graph compile.py compiles.
        cut_graph = prepare_model(export, Path(temporary) / "graphs")
        compare_graph_with_pytorch(reference, cut_graph)
        shutil.move(cut_graph, output_graph)
    print(f"PyTorch/ONNX raw-head check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}: {output_graph}")
    return output_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion", default="default")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    conversions = load_and_validate_model(MODEL_DIR).get("conversion", {})
    if args.conversion not in conversions:
        parser.error(f"unknown conversion {args.conversion!r}")
    source = conversions[args.conversion]["source"]
    validate_source(source)
    path, *_ = Fetcher().fetch_source(source)
    convert(path, args.output_dir.resolve())


if __name__ == "__main__":
    main()
