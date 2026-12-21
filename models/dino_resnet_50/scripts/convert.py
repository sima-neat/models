"""Rebuild DINO ResNet-50 from its pinned checkpoint with surgery.py, and check the exported graph against
torchvision's network.

surgery.py writes torchvision's resnet50 without its classifier (fc is an identity, as facebookresearch/dino's
eval_knn.py builds it) and exports it at 1x3x224x224, returning the global-average-pooled layer4 features
(class_embedding, the embedding DINO's k-NN evaluation uses) and the same layer4 features at each of the 7x7 positions
(patch_embeddings). This script runs torchvision's network with the checkpoint on the same seeded inputs, and moves
model.onnx into --output-dir only once each output keeps the cosine similarity MIN_COSINE with it.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this script
in it with --conversion default:

    scripts/run_model_conversion.sh models/dino_resnet_50 default build/dino_resnet_50/onnx

It writes build/dino_resnet_50/onnx/model.onnx and prints

    torchvision check passed on 4 synthetic inputs, least cosine similarity <cosine>: .../dino_resnet_50/onnx/model.onnx
"""

import shutil
import tempfile
from pathlib import Path

from model_utils.convert import fetch_source, parse_arguments
from surgery import INPUT, INTERFACE, OUTPUTS, prepare_model, synthetic
from utils.convert_helpers import compare_graph_with_torchvision

MODEL_DIR = Path(__file__).resolve().parents[1]
SOURCE = ("file", "dino_resnet50_pretrain.pth")
# Standard-normal inputs the export is compared with torchvision on.
SEEDS = range(123, 127)
# The export computes what torchvision's network computes, so float32 rounding alone keeps the cosine far above this.
MIN_COSINE = 0.99999


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"

    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix=f"{MODEL_DIR.name}-") as temporary:
        reference = embeddings(load_model(source))

        graph = prepare_model(source, Path(temporary))
        similarity = compare_graph_with_torchvision(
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
        f"torchvision check passed on {len(SEEDS)} synthetic inputs, least cosine similarity {similarity:.6f}: "
        f"{output_graph}"
    )

    return output_graph


def validate_source(source):
    declared = (source.get("type"), Path(str(source.get("uri", ""))).name)
    if declared != SOURCE:
        raise ValueError(f"Expected the single checkpoint {SOURCE}, model.yaml declares {declared}")


def load_model(source):
    """torchvision's resnet50 without its classifier, with the checkpoint's weights."""
    import torch

    model = backbone()
    # strict=True raises on any missing or unexpected weight, and the checkpoint has no classifier.
    model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def backbone():
    """torchvision's resnet50 without its classifier, as facebookresearch/dino builds it for evaluation."""
    import torch
    import torchvision

    model = torchvision.models.resnet50(weights=None)
    model.fc = torch.nn.Identity()
    return model


def embeddings(model):
    """The network returning the pooled class embedding and the per-position patch embeddings of layer4."""
    import torch

    class Embeddings(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, pixel_values):
            m = self.model
            x = m.maxpool(m.relu(m.bn1(m.conv1(pixel_values))))
            features = m.layer4(m.layer3(m.layer2(m.layer1(x))))
            return m.avgpool(features).flatten(1), features.flatten(2).transpose(1, 2)

    return Embeddings().eval()


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
