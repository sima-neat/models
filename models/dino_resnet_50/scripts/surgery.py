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
import onnx
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version

HIDDEN_SIZE = 2048
PATCHES = 49
INPUT = "pixel_values"
OUTPUTS = ("class_embedding", "patch_embeddings")
INTERFACE = {INPUT: [1, 3, 224, 224], OUTPUTS[0]: [1, HIDDEN_SIZE], OUTPUTS[1]: [1, PATCHES, HIDDEN_SIZE]}

SEEDS = range(123, 127)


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


def load_network(checkpoint: Path) -> Any:
    import torch

    network = build_network()
    # strict=True raises on any missing or unexpected weight; the checkpoint has no classifier.
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return network.eval()


def validate_export(path: Path) -> None:
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)
    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(INTERFACE):
        raise ValueError(f"Expected the input {INPUT} and the outputs {OUTPUTS}")
    for value in values:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != INTERFACE[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}: {shape}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("The export must be one self-contained ONNX file")


def fold_constants(path: Path) -> None:
    from onnxsim import simplify

    model, valid = simplify(
        onnx.load(path),
        perform_optimization=False,
        overwrite_input_shapes={INPUT: INTERFACE[INPUT]},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded export")
    onnx.save(model, path)


def synthetic(seed: int) -> np.ndarray:
    return np.random.RandomState(seed).standard_normal(INTERFACE[INPUT]).astype(np.float32)


def prepare_model(source: Path, output_dir: Path) -> Path:
    """Rebuild the network from the checkpoint, export it to model.onnx in output_dir with its constants folded, and
    check its interface. Returns the graph's path."""
    import torch

    network = load_network(source)
    graph = output_dir / "model.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            network,
            (torch.from_numpy(synthetic(SEEDS.start)),),
            str(graph),
            input_names=[INPUT],
            output_names=list(OUTPUTS),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    fold_constants(graph)
    validate_export(graph)
    return graph
