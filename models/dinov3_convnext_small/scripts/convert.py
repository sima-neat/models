"""Rebuild DINOv3 ConvNeXt Small from its pinned timm checkpoint with surgery.py, and check the exported graph
against timm's network.

surgery.py writes timm's convnext_small in plain PyTorch with tanh-form GELUs and exports it at 1x3x224x224. Its
outputs are those of Meta's DINOv3 ConvNeXt: the final LayerNorm of the 7x7 feature map averaged over its positions
(class_embedding, timm's pooled embedding) and the same LayerNorm at each of the 49 positions (patch_embeddings). This
script runs timm's network with its exact GELU on the same seeded inputs, and moves model.onnx into --output-dir only
once each output keeps the cosine similarity MIN_COSINE with it.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this script
in it with --conversion default:

    scripts/run_model_conversion.sh models/dinov3_convnext_small default build/dinov3_convnext_small/onnx

It writes build/dinov3_convnext_small/onnx/model.onnx and prints

    timm check passed on 4 synthetic inputs, least cosine similarity <cosine>: .../dinov3_convnext_small/onnx/model.onnx
"""

import shutil
import tempfile
from pathlib import Path

from model_utils.convert import fetch_source, parse_arguments
from surgery import HIDDEN_SIZE, INPUT, INTERFACE, OUTPUTS, prepare_model, synthetic
from utils.convert_helpers import compare_graph_with_timm, validate_config

MODEL_DIR = Path(__file__).resolve().parents[1]
ARCHITECTURE = "convnext_small"
SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json", "LICENSE.md"])
# Standard-normal inputs the export is compared with timm on.
SEEDS = range(123, 127)
# The least cosine similarity of each output with timm's exact network on the synthetic inputs, just under the
# 0.999960 the tanh GELU measures.
MIN_COSINE = 0.99995


def convert(source, output_dir):
    import torch

    validate_config(source.parent, ARCHITECTURE, HIDDEN_SIZE)
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"

    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix=f"{MODEL_DIR.name}-") as temporary:
        reference = embeddings(load_model(source))

        graph = prepare_model(source, Path(temporary))
        similarity = compare_graph_with_timm(
            reference,
            graph,
            seeds=SEEDS,
            min_cosine=MIN_COSINE,
            input_name=INPUT,
            outputs=OUTPUTS,
            interface=INTERFACE,
            synthetic=synthetic,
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


def load_model(source):
    """timm's convnext_small without a classifier, with the checkpoint's weights."""
    import timm
    from safetensors.torch import load_file

    model = timm.create_model(ARCHITECTURE, pretrained=False, num_classes=0)
    # strict=True raises on any missing or unexpected weight.
    model.load_state_dict(load_file(source), strict=True)
    return model.eval()


def embeddings(model):
    """timm's network returning the class embedding, which is its pooled output, and the patch embeddings."""
    import torch

    class Embeddings(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, pixel_values):
            features = self.model.forward_features(pixel_values)
            patches = self.model.head.norm(features).flatten(2).transpose(1, 2)
            return self.model.forward_head(features), patches

    return Embeddings().eval()


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
