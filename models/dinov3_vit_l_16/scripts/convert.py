"""Rebuild DINOv3 ViT-L/16 from the pinned timm checkpoint with surgery.py, check the graph against timm's own forward
pass at 1x3x224x224, and publish it as model.onnx.

surgery.py rebuilds the encoder from the checkpoint, with timm's rotary sines and cosines of the 14x14 patch grid of a
224x224 image, and exports the graph. This script then runs timm's DINOv3, with exact GELU, returning the final-norm
class token and the 196 patch tokens without the 4 register tokens, as Meta's DINOv3 returns them, and the graph in
ONNX Runtime on seeded inputs, and requires each output to keep MIN_COSINE with timm's. Only then is model.onnx
moved into --output-dir.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this script
in it with --conversion default:

    scripts/run_model_conversion.sh models/dinov3_vit_l_16 default build/dinov3_vit_l_16/onnx

It writes build/dinov3_vit_l_16/onnx/model.onnx and prints

    timm check passed on 4 synthetic inputs, least cosine similarity <cosine>: .../dinov3_vit_l_16/onnx/model.onnx
"""

import shutil
import tempfile
from pathlib import Path

from model_utils.convert import fetch_source, parse_arguments
from surgery import (
    HIDDEN_SIZE,
    IMAGE_SIZE,
    INPUTS,
    OUTPUTS,
    REGISTERS,
    prepare_model,
    synthetic_pixels,
)
from utils.convert_helpers import compare_graph_with_timm, validate_config

MODEL_DIR = Path(__file__).resolve().parents[1]
ARCHITECTURE = "vit_large_patch16_dinov3"
SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json", "LICENSE.md"])
# Standard-normal inputs the export is compared with timm on.
SEEDS = range(123, 127)
# The export's least cosine with timm's DINOv3 per output on the seeded inputs, just under the 0.9999595 the patch
# embeddings measured: the tanh form is not exact GELU.
MIN_COSINE = 0.99995


def convert(checkpoint, output_dir):
    import torch

    validate_config(checkpoint.parent, ARCHITECTURE, HIDDEN_SIZE)
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"

    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        reference = embedding_model(load_model(checkpoint))

        graph = prepare_model(checkpoint, Path(temporary))
        similarity = compare_graph_with_timm(
            reference,
            graph,
            seeds=SEEDS,
            min_cosine=MIN_COSINE,
            inputs=INPUTS,
            outputs=OUTPUTS,
            synthetic_pixels=synthetic_pixels,
        )

        # Only a graph that passed the check reaches the output directory.
        shutil.move(graph, output_graph)

    print(
        f"timm check passed on {len(SEEDS)} synthetic inputs, least cosine similarity {similarity:.6f}: {output_graph}"
    )

    return output_graph


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def load_model(checkpoint):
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

    prefix = dinov3.num_prefix_tokens

    class Embeddings(nn.Module):
        def __init__(self):
            super().__init__()
            self.dinov3 = dinov3

        def forward(self, pixel_values):
            tokens = self.dinov3.forward_features(pixel_values)
            return tokens[:, 0], tokens[:, prefix:]

    return Embeddings().eval()


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
