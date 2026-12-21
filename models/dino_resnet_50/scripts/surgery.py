"""Build DINO ResNet-50 for the MLA from its checkpoint and export it to ONNX.

The network is torchvision's resnet50 without its classifier, with torchvision's module names so the checkpoint loads
strictly, and the outputs convert.py checks the export against: the pooled layer4 features (class_embedding) and the
layer4 features at each of the 7x7 positions (patch_embeddings). It is defined here a second time, as in the DINOv3
ConvNeXt recipes, so that a change for the compiler is an edit to this module, which convert.py checks against
torchvision's network. A ResNet needs no change, so this export computes exactly what torchvision's network computes.

convert.py calls prepare_model and publishes the graph it returns, which compile.py compiles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from model_registry.dependencies import onnx_opset_version
from utils import surgery_helpers as graph

HIDDEN_SIZE = 2048
PATCHES = 49
INPUT = "pixel_values"
OUTPUTS = ("class_embedding", "patch_embeddings")
INTERFACE = {INPUT: [1, 3, 224, 224], OUTPUTS[0]: [1, HIDDEN_SIZE], OUTPUTS[1]: [1, PATCHES, HIDDEN_SIZE]}

# The seed of the input torch traces the export with.
EXPORT_SEED = 123


def prepare_model(source: Path, output_dir: Path) -> Path:
    """Rebuild the network from the checkpoint, export it to model.onnx in output_dir with its constants folded, and
    check its interface. Returns the graph's path."""
    import torch

    network = load_network(source)
    output = output_dir / "model.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            network,
            (torch.from_numpy(synthetic(EXPORT_SEED)),),
            str(output),
            input_names=[INPUT],
            output_names=list(OUTPUTS),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    graph.fold_constants(output, INPUT, INTERFACE[INPUT])
    graph.validate_export(output, INPUT, OUTPUTS, INTERFACE)
    return output


def load_network(checkpoint: Path) -> Any:
    import torch

    network = build_network()
    # strict=True raises on any missing or unexpected weight, and the checkpoint has no classifier.
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return network.eval()


def build_network() -> Any:
    """torchvision's resnet50 without its classifier, returning the class and patch embeddings. torch is imported
    here so the module loads on a DevKit without it."""
    import torch
    import torchvision

    class ResNet50Embeddings(torchvision.models.ResNet):
        def __init__(self) -> None:
            super().__init__(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3])
            self.fc = torch.nn.Identity()

        def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x = self.maxpool(self.relu(self.bn1(self.conv1(pixel_values))))
            features = self.layer4(self.layer3(self.layer2(self.layer1(x))))
            return self.avgpool(features).flatten(1), features.flatten(2).transpose(1, 2)

    return ResNet50Embeddings()


def synthetic(seed: int) -> np.ndarray:
    return np.random.RandomState(seed).standard_normal(INTERFACE[INPUT]).astype(np.float32)
