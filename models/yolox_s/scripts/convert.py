"""Export Megvii's YOLOX-s from its official checkpoint and cut it at its nine raw heads.

See docs/getting-started.md for the conversion environment and command.
"""

import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session, validate_export
from surgery import HEADS, INPUT, INPUT_SHAPE, OUTPUTS, SOURCE_OUTPUT_SHAPES, prepare_model
from utils.convert_helpers import compare_heads

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "yolox_s.pth"
MODEL = "yolox_s"
# Torch Hub supplies the upstream architecture at a pinned commit without downloading weights.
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
        validate_export(export, {INPUT: INPUT_SHAPE}, SOURCE_OUTPUT_SHAPES)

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
    import torch

    detector = torch.hub.load(
        UPSTREAM, MODEL, pretrained=False, device="cpu", trust_repo=True, skip_validation=True
    ).eval()
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    detector.load_state_dict(checkpoint["model"], strict=True)
    detector.requires_grad_(False)

    return detector


def export_model(detector, path):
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
    session = open_session(graph)

    for seed in SEEDS:
        sample = np.random.RandomState(seed).uniform(0, 255, INPUT_SHAPE).astype(np.float32)
        expected = raw_heads(detector, sample)
        actual = session.run(OUTPUTS, {INPUT: sample})
        compare_heads(expected, actual, rtol=RTOL, atol=ATOL)


def raw_heads(detector, sample):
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
