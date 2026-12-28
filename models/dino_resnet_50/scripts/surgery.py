"""Rebuild DINO ResNet-50 without its classifier and export its class and patch embeddings for convert.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import fold_constants, synthetic_input, validate_export

HIDDEN_SIZE = 2048
PATCHES = 49
INPUT = "pixel_values"
OUTPUTS = ("class_embedding", "patch_embeddings")
INTERFACE = {INPUT: [1, 3, 224, 224], OUTPUTS[0]: [1, HIDDEN_SIZE], OUTPUTS[1]: [1, PATCHES, HIDDEN_SIZE]}

# The seed of the input torch traces the export with.
EXPORT_SEED = 123


def prepare_model(source: Path, output_dir: Path) -> Path:
    import torch

    network = load_network(source)
    output = output_dir / "model.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            network,
            (torch.from_numpy(synthetic_input(EXPORT_SEED, INTERFACE[INPUT])),),
            str(output),
            input_names=[INPUT],
            output_names=list(OUTPUTS),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    fold_constants(output, {INPUT: INTERFACE[INPUT]})
    validate_export(output, {INPUT: INTERFACE[INPUT]}, {name: INTERFACE[name] for name in OUTPUTS})
    return output


def load_network(checkpoint: Path) -> Any:
    import torch

    network = build_network()
    # strict=True raises on any missing or unexpected weight, and the checkpoint has no classifier.
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return network.eval()


def build_network() -> Any:
    # torch is imported inside so the module loads on a DevKit without it.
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
