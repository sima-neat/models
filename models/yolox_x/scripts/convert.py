"""Export Megvii's original YOLOX-X forward pass, cut it at its nine raw heads with surgery.py, and check the
converted ONNX against PyTorch.

The checkpoint is a verified official release asset. Torch Hub supplies the original architecture
at a full upstream commit; no checkpoint is downloaded by Hub.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/yolox_x default build/yolox_x/onnx

It writes build/yolox_x/onnx/model.onnx and prints

    PyTorch/ONNX raw-head check passed with seeds 123-132: .../build/yolox_x/onnx/model.onnx
"""

import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from surgery import HEADS, INPUT, INPUT_SHAPE, OUTPUTS, SOURCE_OUTPUT_SHAPES, prepare_model
from utils.convert_helpers import compare_heads, open_session, validate_export

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "yolox_x.pth"
MODEL = "yolox_x"
UPSTREAM = "Megvii-BaseDetection/YOLOX:419778480ab6ec0590e5d3831b3afb3b46ab2aa3"
# Random images in [0, 255], and how far each raw head may be from PyTorch on them.
SEEDS = range(123, 133)
RTOL, ATOL = 1e-3, 1e-3


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)

    detector = load_model(source)

    with tempfile.TemporaryDirectory(prefix=f"{MODEL}-") as temporary:
        work = Path(temporary)
        export = export_model(detector, work / "export.onnx")
        validate_export(export)

        # compile.py compiles the graph cut at its raw heads, so that graph is the one checked and published.
        cut_graph = prepare_model(export, work / "graphs")
        compare_outputs(detector, cut_graph)
        shutil.move(cut_graph, output_graph)

    print(f"PyTorch/ONNX raw-head check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}: {output_graph}")

    return output_graph


def validate_source(source):
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", CHECKPOINT):
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared}")


def load_model(source):
    """Load the original YOLOX architecture from Torch Hub with the official checkpoint's weights."""
    import torch

    detector = torch.hub.load(
        UPSTREAM, MODEL, pretrained=False, device="cpu", trust_repo=True, skip_validation=True
    ).eval()
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    detector.load_state_dict(checkpoint["model"], strict=True)
    detector.requires_grad_(False)

    return detector


def export_model(detector, path):
    """Export the upstream eval forward to ONNX, with its in-graph box decode and sigmoid."""
    import torch

    # The default eval forward decodes xywh and applies sigmoid, exactly as upstream inference does.
    sample = torch.zeros(INPUT_SHAPE, dtype=torch.float32)
    with torch.inference_mode():
        torch.onnx.export(
            detector,
            sample,
            str(path),
            input_names=[INPUT],
            output_names=list(SOURCE_OUTPUT_SHAPES),
            opset_version=onnx_opset_version(),
            dynamic_axes=None,
            do_constant_folding=True,
            dynamo=False,
        )

    return path


def compare_outputs(detector, graph):
    """Compare the nine raw heads of the cut graph with the official model's prediction Convs on each seed."""
    session = open_session(graph)

    for seed in SEEDS:
        sample = np.random.RandomState(seed).uniform(0, 255, INPUT_SHAPE).astype(np.float32)
        expected = raw_heads(detector, sample)
        actual = session.run(OUTPUTS, {INPUT: sample})
        compare_heads(expected, actual, rtol=RTOL, atol=ATOL)


def raw_heads(detector, sample):
    """Run the official model on sample and return the output of each prediction Conv, by surgery's output name."""
    import torch

    heads = {}
    # surgery.py names each head by its Conv weight. The Conv module is that weight's owner.
    hooks = [
        detector.get_submodule(weight.removesuffix(".weight")).register_forward_hook(
            lambda module, inputs, output, name=name: heads.__setitem__(name, output.numpy())
        )
        for name, weight in HEADS.items()
    ]
    try:
        with torch.inference_mode():
            detector(torch.from_numpy(sample))
    finally:
        for hook in hooks:
            hook.remove()

    return heads


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
