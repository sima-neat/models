"""Rebuild DINOv3 ConvNeXt Large from its pinned timm checkpoint with surgery.py, and check the exported graph
against timm's network.

surgery.py writes timm's convnext_large in plain PyTorch with tanh-form GELUs and exports it at 1x3x224x224. Its
outputs are those of Meta's DINOv3 ConvNeXt: the final LayerNorm of the 7x7 feature map averaged over its positions
(class_embedding, timm's pooled embedding) and the same LayerNorm at each of the 49 positions (patch_embeddings). This
script runs timm's network with its exact GELU on the same seeded inputs, and moves model.onnx into --output-dir only
once each output keeps the cosine similarity MIN_COSINE with it.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model
from surgery import HIDDEN_SIZE, INPUT, INTERFACE, OUTPUTS, SEEDS, prepare_model, synthetic

MODEL_DIR = Path(__file__).resolve().parents[1]
ARCHITECTURE = "convnext_large"
SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json", "LICENSE.md"])
# The least cosine similarity of each output with timm's exact network on the synthetic inputs, just under the
# 0.999973 the tanh GELU measures.
MIN_COSINE = 0.99996


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def validate_config(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    declared = (config.get("architecture"), config.get("num_classes"), config.get("num_features"))
    if declared != (ARCHITECTURE, 0, HIDDEN_SIZE):
        raise ValueError(f"config.json declares {declared}, expected {(ARCHITECTURE, 0, HIDDEN_SIZE)}")


def load_timm_network(source):
    """timm's convnext_large without a classifier, with the checkpoint's weights."""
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


def cosine(expected, actual):
    expected, actual = (np.asarray(value, np.float64).ravel() for value in (expected, actual))
    return float(expected @ actual / (np.linalg.norm(expected) * np.linalg.norm(actual)))


def compare_outputs(name, expected, actual):
    """Return the output's cosine similarity with timm's, failing on a shape change, NaN or a low cosine."""
    if expected.shape != actual.shape or list(actual.shape) != INTERFACE[name]:
        raise ValueError(f"Unexpected shape for {name}: {actual.shape}")
    if not np.isfinite(actual).all():
        raise ValueError(f"Non-finite {name}")
    similarity = cosine(expected, actual)
    if similarity < MIN_COSINE:
        raise ValueError(f"{name} has cosine similarity {similarity:.6f} with timm's network (least {MIN_COSINE})")
    return similarity


def compare_graph_with_timm(reference, graph):
    """Run timm's network and the graph on each seeded input; return the least cosine similarity of an output."""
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


def convert(source, output_dir):
    import torch

    validate_config(source.parent)
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_DIR.name}-") as temporary:
        reference = embeddings(load_timm_network(source))
        graph = prepare_model(source, Path(temporary))
        similarity = compare_graph_with_timm(reference, graph)
        shutil.move(graph, output_graph)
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
