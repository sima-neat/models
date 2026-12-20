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

import numpy as np
from model_utils.convert import fetch_source, parse_arguments
from surgery import INPUT, INTERFACE, OUTPUTS, SEEDS, prepare_model, synthetic

MODEL_DIR = Path(__file__).resolve().parents[1]
SOURCE = ("file", "dino_resnet50_pretrain.pth")
# The export computes what torchvision's network computes; float32 rounding alone keeps the cosine far above this.
MIN_COSINE = 0.99999


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_DIR.name}-") as temporary:
        reference = embeddings(load_torchvision_network(source))
        graph = prepare_model(source, Path(temporary))
        similarity = compare_graph_with_torchvision(reference, graph)
        shutil.move(graph, output_graph)
    print(
        f"torchvision check passed on {len(SEEDS)} synthetic inputs, least cosine similarity {similarity:.6f}: "
        f"{output_graph}"
    )
    return output_graph


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


def validate_source(source):
    declared = (source.get("type"), Path(str(source.get("uri", ""))).name)
    if declared != SOURCE:
        raise ValueError(f"Expected the single checkpoint {SOURCE}, model.yaml declares {declared}")


def backbone():
    """torchvision's resnet50 without its classifier, as facebookresearch/dino builds it for evaluation."""
    import torch
    import torchvision

    model = torchvision.models.resnet50(weights=None)
    model.fc = torch.nn.Identity()
    return model


def load_torchvision_network(source):
    """torchvision's resnet50 without its classifier, with the checkpoint's weights."""
    import torch

    model = backbone()
    # strict=True raises on any missing or unexpected weight; the checkpoint has no classifier.
    model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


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


def cosine(expected, actual):
    expected, actual = (np.asarray(value, np.float64).ravel() for value in (expected, actual))
    return float(expected @ actual / (np.linalg.norm(expected) * np.linalg.norm(actual)))


def compare_outputs(name, expected, actual):
    """Return the output's cosine similarity with torchvision's, failing on a shape change, NaN or a low cosine."""
    if expected.shape != actual.shape or list(actual.shape) != INTERFACE[name]:
        raise ValueError(f"Unexpected shape for {name}: {actual.shape}")
    if not np.isfinite(actual).all():
        raise ValueError(f"Non-finite {name}")
    similarity = cosine(expected, actual)
    if similarity < MIN_COSINE:
        raise ValueError(
            f"{name} has cosine similarity {similarity:.6f} with torchvision's network (least {MIN_COSINE})"
        )
    return similarity


def compare_graph_with_torchvision(reference, graph):
    """Run torchvision's network and the graph on each seeded input; return the least cosine similarity of an output."""
    import onnxruntime as ort
    import torch

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
    similarities = []
    for seed in SEEDS:
        sample = synthetic(seed)
        with torch.inference_mode():
            expected = [value.numpy() for value in reference(torch.from_numpy(sample))]
        actual = session.run(list(OUTPUTS), {INPUT: sample})
        similarities += [
            compare_outputs(name, want, got) for name, want, got in zip(OUTPUTS, expected, actual, strict=True)
        ]
    return min(similarities)


if __name__ == "__main__":
    main()
