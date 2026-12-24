"""Export the pinned EfficientNet-Lite3 checkpoint (timm, Google's ImageNet weights) to a static ONNX graph.

See docs/getting-started.md for environment setup and commands.
"""

import shutil
import tempfile
from pathlib import Path

from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import fold_constants, synthetic_input, validate_export
from utils import convert_helpers as helpers

MODEL_DIR = Path(__file__).resolve().parents[1]
# The weights use TensorFlow's "SAME" padding. At the fixed input size it exports as a static Pad node before each
# of the five stride-2 convolutions; every other convolution pads symmetrically.
ARCHITECTURE = "tf_efficientnet_lite3"
CLASS_COUNT = 1000
INTERFACE = {"pixel_values": [1, 3, 300, 300], "logits": [1, CLASS_COUNT]}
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

    with tempfile.TemporaryDirectory(prefix="efficientnet_lite3-") as temporary:
        exported = Path(temporary) / "export.onnx"
        export_model(model, exported)
        fold_constants(exported, {"pixel_values": INTERFACE["pixel_values"]})
        validate_export(
            exported, {"pixel_values": INTERFACE["pixel_values"]}, {name: INTERFACE[name] for name in OUTPUTS}
        )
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

    sample = synthetic_input(SEEDS[0], INTERFACE["pixel_values"])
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
    helpers.compare_with_pytorch(model, path, SEEDS, INTERFACE, OUTPUTS, rtol=RTOL, atol=ATOL)


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
