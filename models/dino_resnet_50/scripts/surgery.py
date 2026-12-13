"""Build DINO ResNet-50 for the MLA from the converted weights, export it to ONNX and check it against the reference.

The network is torchvision's resnet50 without its classifier, with torchvision's module names so the weights load
strictly, and the outputs of convert.py's reference.onnx: the pooled layer4 features (class_embedding) and the layer4
features at each of the 7x7 positions (patch_embeddings). It is defined here a second time, as in the DINOv3 ConvNeXt
recipes, so that compile.py compiles a graph exported from weights.pth and a change for the compiler is an edit to
this module, which export_network checks against reference.onnx in ONNX Runtime. A ResNet needs no change, so this
export computes exactly what the reference computes.

compile.py calls export_network. To get the FP32 ONNX on a host, run:

    python models/dino_resnet_50/scripts/surgery.py --weights weights.pth --reference reference.onnx \
        --output model.onnx
"""

from __future__ import annotations

import argparse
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
# The export computes what the reference computes; float32 rounding alone keeps the cosine far above this.
MIN_COSINE = 0.99999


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


def load_network(weights: Path) -> Any:
    import torch

    network = build_network()
    network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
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


def cosine(expected: np.ndarray, actual: np.ndarray) -> float:
    expected, actual = (np.asarray(value, np.float64).ravel() for value in (expected, actual))
    return float(expected @ actual / (np.linalg.norm(expected) * np.linalg.norm(actual)))


def compare_outputs(name: str, expected: np.ndarray, actual: np.ndarray) -> float:
    """Return the output's cosine similarity with the reference, failing on a shape change, NaN or a low cosine."""
    if expected.shape != actual.shape or list(actual.shape) != INTERFACE[name]:
        raise ValueError(f"Unexpected shape for {name}: {actual.shape}")
    if not np.isfinite(actual).all():
        raise ValueError(f"Non-finite {name}")
    similarity = cosine(expected, actual)
    if similarity < MIN_COSINE:
        raise ValueError(f"{name} has cosine similarity {similarity:.6f} with the reference (least {MIN_COSINE})")
    return similarity


def export_network(weights: Path, reference: Path, output: Path) -> Path:
    """Export the network from weights.pth to output, then check it against reference.onnx in ONNX Runtime."""
    import onnxruntime as ort
    import torch

    torch.set_num_threads(4)
    network = load_network(weights)
    with torch.inference_mode():
        torch.onnx.export(
            network,
            (torch.from_numpy(synthetic(SEEDS.start)),),
            str(output),
            input_names=[INPUT],
            output_names=list(OUTPUTS),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    fold_constants(output)
    validate_export(output)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    sessions = [
        ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        for path in (reference, output)
    ]
    similarities = []
    for seed in SEEDS:
        expected, actual = (session.run(list(OUTPUTS), {INPUT: synthetic(seed)}) for session in sessions)
        similarities += [
            compare_outputs(name, value, candidate) for name, value, candidate in zip(OUTPUTS, expected, actual)
        ]
    print(
        f"Reference check passed on {len(SEEDS)} synthetic inputs, least cosine similarity {min(similarities):.6f}: "
        f"{output}",
        flush=True,
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True, help="weights.pth from the conversion")
    parser.add_argument("--reference", type=Path, required=True, help="reference.onnx from the conversion")
    parser.add_argument("--output", type=Path, required=True, help="ONNX file to write")
    args = parser.parse_args()
    export_network(*(path.expanduser().resolve() for path in (args.weights, args.reference, args.output)))


if __name__ == "__main__":
    main()
