"""Build PatchCore's Wide ResNet-50-2 patch feature extractor from its timm checkpoint and export it to ONNX.

The network is the part of torchvision's wide_resnet50_2 up to layer3, with the feature embedding of anomalib's
PatchCore on top: layer2 (512 channels, 28x28) and layer3 (1024 channels, 14x14) each pass a 3x3 average pool with
stride 1 and padding 1, layer3 is upsampled bilinearly to 28x28, and the two concatenate into 1,536 channels. layer4
and the classifier are not part of it. convert.py calls prepare_model and publishes the graph it returns, which
compile.py compiles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from model_registry.dependencies import onnx_opset_version
from model_utils.onnx_graph import fold_constants, synthetic_input, validate_export

INPUT = "pixel_values"
OUTPUTS = ("patch_features",)
LAYER2_CHANNELS = 512
LAYER3_CHANNELS = 1024
FEATURES = LAYER2_CHANNELS + LAYER3_CHANNELS
GRID = 28
INTERFACE = {INPUT: [1, 3, 224, 224], OUTPUTS[0]: [1, FEATURES, GRID, GRID]}
# The seed of the input torch traces the export with.
EXPORT_SEED = 123


def prepare_model(source: Path, output_dir: Path) -> Path:
    """Rebuild the network from the checkpoint, export it to model.onnx in output_dir with its constants folded, and
    check its interface. Returns the graph's path."""
    import torch

    network = load_network(source)
    graph = output_dir / "model.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            network,
            (torch.from_numpy(synthetic_input(EXPORT_SEED, INTERFACE[INPUT])),),
            str(graph),
            input_names=[INPUT],
            output_names=list(OUTPUTS),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    fold_constants(graph, {INPUT: INTERFACE[INPUT]})
    validate_export(graph, {INPUT: INTERFACE[INPUT]}, {name: INTERFACE[name] for name in OUTPUTS})
    return graph


def build_network() -> Any:
    """torchvision's wide_resnet50_2 returning PatchCore's patch features. torch is imported here so the tests can
    load this script without it."""
    import torch
    import torch.nn.functional as F
    from torchvision.models import wide_resnet50_2

    class PatchFeatures(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # The whole network, so the checkpoint loads strictly; forward stops after layer3.
            self.backbone = wide_resnet50_2(weights=None)
            self.pool = torch.nn.AvgPool2d(3, stride=1, padding=1)

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            net = self.backbone
            x = net.maxpool(net.relu(net.bn1(net.conv1(pixel_values))))
            layer2 = net.layer2(net.layer1(x))
            layer3 = net.layer3(layer2)
            layer2, layer3 = self.pool(layer2), self.pool(layer3)
            # anomalib's F.interpolate(mode="bilinear"), whose align_corners defaults to False.
            layer3 = F.interpolate(layer3, size=layer2.shape[-2:], mode="bilinear", align_corners=False)
            return torch.cat((layer2, layer3), 1)

    return PatchFeatures()


def load_network(checkpoint: Path) -> Any:
    from safetensors.torch import load_file

    network = build_network()
    # strict=True raises on any missing or unexpected weight.
    network.backbone.load_state_dict(load_file(checkpoint), strict=True)
    return network.eval()
