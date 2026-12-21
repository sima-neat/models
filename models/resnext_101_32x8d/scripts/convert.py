"""Export the pinned ResNeXt-101 32x8d checkpoint (timm, torchvision's ImageNet weights) to a static ONNX graph.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/resnext_101_32x8d default build/resnext_101_32x8d/onnx

It compares the graph with PyTorch, writes build/resnext_101_32x8d/onnx/model.onnx and prints
"PyTorch/ONNX check passed on 4 synthetic inputs: <path>". The graph compiles as exported, without graph surgery.
"""

import shutil
import tempfile
from pathlib import Path

from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from utils import convert_helpers as helpers

MODEL_DIR = Path(__file__).resolve().parents[1]
ARCHITECTURE = "resnext101_32x8d"
CLASS_COUNT = 1000
INTERFACE = {"pixel_values": [1, 3, 224, 224], "logits": [1, CLASS_COUNT]}
OUTPUTS = ("logits",)
SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json"])
# Standard-normal inputs, and how far each logit may be from PyTorch on them.
SEEDS = range(123, 127)
RTOL, ATOL = 1e-3, 1e-3


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"

    torch.set_num_threads(4)
    model = load_model(source)

    with tempfile.TemporaryDirectory(prefix="resnext_101_32x8d-") as temporary:
        exported = Path(temporary) / "export.onnx"
        export_model(model, exported)
        helpers.fold_constants(exported, "pixel_values", INTERFACE["pixel_values"])
        helpers.validate_export(exported, INTERFACE, OUTPUTS)
        compare_outputs(model, exported)

        # Only a graph that passed every check reaches the output directory.
        shutil.move(exported, output_graph)

    print(f"PyTorch/ONNX check passed on {len(SEEDS)} synthetic inputs: {output_graph}")

    return output_graph


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def load_model(source):
    import timm
    from safetensors.torch import load_file

    helpers.validate_config(source.parent, ARCHITECTURE, CLASS_COUNT)
    model = timm.create_model(ARCHITECTURE, pretrained=False, num_classes=CLASS_COUNT)
    # strict=True raises on any missing or unexpected weight.
    model.load_state_dict(load_file(source), strict=True)

    return model.cpu().float().eval()


def export_model(model, path):
    import torch

    sample = helpers.synthetic_input(SEEDS[0], INTERFACE["pixel_values"])
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (torch.from_numpy(sample),),
            str(path),
            input_names=["pixel_values"],
            output_names=list(OUTPUTS),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )


def compare_outputs(model, path):
    """Run the seeded inputs through the timm model and the exported graph and require matching logits."""
    helpers.compare_with_pytorch(model, path, SEEDS, INTERFACE, OUTPUTS, rtol=RTOL, atol=ATOL)


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
