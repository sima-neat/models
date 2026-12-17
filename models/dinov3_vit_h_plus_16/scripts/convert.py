"""Rebuild DINOv3 ViT-H+/16 from the pinned timm checkpoint with surgery.py, check the graph against timm's own forward
pass at 1x3x224x224, and publish it as model.onnx.

surgery.py rebuilds the encoder from the checkpoint, with timm's rotary sines and cosines of the 14x14 patch grid of a
224x224 image, and exports the graph, with its 3.4 GB of weights in model.onnx.data beside it. This script then runs
timm's DINOv3, returning the final-norm class token and the 196 patch tokens without the 4 register tokens, as Meta's
DINOv3 returns them, and the graph in ONNX Runtime on seeded inputs, and requires each output to keep surgery.py's
MIN_COSINE with timm's. Only then are model.onnx and model.onnx.data moved into --output-dir.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model
from surgery import (
    HIDDEN_SIZE,
    IMAGE_SIZE,
    INPUTS,
    OUTPUTS,
    REGISTERS,
    SEEDS,
    WEIGHTS_FILE,
    compare_embeddings,
    prepare_model,
    synthetic_pixels,
)

MODEL_DIR = Path(__file__).resolve().parents[1]

ARCHITECTURE = "vit_huge_plus_patch16_dinov3"
SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json", "LICENSE.md"])


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def validate_config(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    declared = (config.get("architecture"), config.get("num_features"))
    if declared != (ARCHITECTURE, HIDDEN_SIZE):
        raise ValueError(f"config.json declares {declared}, expected {(ARCHITECTURE, HIDDEN_SIZE)}")


def load_dinov3(checkpoint):
    import timm
    import torch
    from safetensors.torch import load_file

    # At a fixed 224x224 input timm computes the rotary embedding once, so the export holds it as a constant.
    model = timm.create_model(
        ARCHITECTURE, pretrained=False, num_classes=0, img_size=IMAGE_SIZE, dynamic_img_size=False
    )
    # strict=True raises on any missing or unexpected weight.
    model.load_state_dict(load_file(checkpoint), strict=True)
    if model.num_prefix_tokens != 1 + REGISTERS:
        raise ValueError(f"Expected a class token and {REGISTERS} registers, found {model.num_prefix_tokens} tokens")
    return model.to(torch.float32).eval()


def embedding_model(dinov3):
    """timm's DINOv3 returning the package outputs: the final-norm class token and the patch tokens."""
    from torch import nn

    class Embeddings(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.dinov3 = model
            self.prefix = model.num_prefix_tokens

        def forward(self, pixel_values):
            tokens = self.dinov3.forward_features(pixel_values)
            return tokens[:, 0], tokens[:, self.prefix:]

    return Embeddings(dinov3).eval()


def timm_outputs(reference):
    """Run timm's DINOv3 on each seeded input and return (pixels, expected outputs) pairs."""
    import torch

    samples = []
    with torch.inference_mode():
        for seed in SEEDS:
            pixels = synthetic_pixels(seed)
            expected = [output.numpy() for output in reference(torch.from_numpy(pixels))]
            samples.append((pixels, expected))
    return samples


def compare_graph_with_timm(expected_outputs, graph):
    """Run the graph in ONNX Runtime on each seeded input; return the least cosine similarity of an output."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
    (input_name,) = INPUTS
    similarities = []
    for pixels, expected in expected_outputs:
        similarities.append(compare_embeddings(expected, session.run(list(OUTPUTS), {input_name: pixels})))
    return min(similarities)


def convert(checkpoint, output_dir):
    import torch

    validate_config(checkpoint.parent)
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        reference = embedding_model(load_dinov3(checkpoint))
        expected_outputs = timm_outputs(reference)
        # Release timm's 3.4 GB weights before surgery.py loads the checkpoint again to rebuild and export.
        del reference
        graph = prepare_model(checkpoint, Path(temporary))
        similarity = compare_graph_with_timm(expected_outputs, graph)
        shutil.move(graph, output_graph)
        shutil.move(Path(temporary) / WEIGHTS_FILE, output_dir / WEIGHTS_FILE)
    print(
        f"timm check passed on {len(SEEDS)} synthetic inputs, least cosine similarity {similarity:.6f}: {output_graph}"
    )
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
