"""Export SegFormer-B0 (ADE20K, 512x512) from its Hugging Face checkpoint and check ONNX against PyTorch.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/segformer_b0_ade_512 default build/segformer_b0_ade_512/onnx

It writes build/segformer_b0_ade_512/onnx/model.onnx and prints

    Synthetic-input PyTorch/ONNX logits check passed with seeds 123-132: .../build/segformer_b0_ade_512/onnx/model.onnx

The converted graph carries no precision marks: quantize.py marks a copy for the w8a8_mixed build at compile time.
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from utils.convert_helpers import compare_logits, fold_constants, open_session, validate_export

MODEL_DIR = Path(__file__).resolve().parents[1]

FILES = ("config.json", "model.safetensors")
EXPORTER = "4.57.1"
IMAGE_SIZE = 512
CLASS_COUNT = 150
# The decode head predicts at a quarter of the input resolution. The CPU upsamples the logits.
INTERFACE = {
    "pixel_values": [1, 3, IMAGE_SIZE, IMAGE_SIZE],
    "logits": [1, CLASS_COUNT, IMAGE_SIZE // 4, IMAGE_SIZE // 4],
}
# Random inputs, how far each logit may be from PyTorch's, and the share of pixels that must keep their class.
SEEDS = range(123, 133)
RTOL, ATOL = 1e-3, 1e-3
MIN_CLASS_AGREEMENT = 0.999


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)
    reference = load_model(source.parent)

    with tempfile.TemporaryDirectory(prefix="segformer-") as temporary:
        exported = Path(temporary) / "model.onnx"
        export_model(reference, exported)
        fold_constants(exported, "pixel_values", INTERFACE["pixel_values"])
        validate_export(exported, INTERFACE)
        compare_outputs(reference, exported)
        shutil.move(exported, output_graph)

    print(f"Synthetic-input PyTorch/ONNX logits check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}: {output_graph}")

    return output_graph


def validate_source(source):
    files = {item["path"] for item in source.get("files", [])}
    if source.get("type") != "file_set" or source.get("entrypoint") != "config.json" or files != set(FILES):
        raise ValueError(f"the source must be SegFormer's {', '.join(FILES)}, opened at config.json")


def load_model(directory):
    """Load the checkpoint files in directory with the pinned transformers, offline."""
    import transformers
    from transformers import SegformerForSemanticSegmentation

    if transformers.__version__ != EXPORTER:
        raise RuntimeError(f"Expected transformers {EXPORTER}, found {transformers.__version__}")

    model = SegformerForSemanticSegmentation.from_pretrained(directory, local_files_only=True).eval()
    if model.config.num_labels != CLASS_COUNT:
        raise ValueError(f"Expected {CLASS_COUNT} ADE20K classes, the checkpoint has {model.config.num_labels}")

    return model


def export_model(model, path):
    """Export the network with the logits as its only output."""
    import torch

    class Logits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, pixel_values):
            return self.model(pixel_values=pixel_values).logits

    # A new module starts in training mode, and the export restores that mode to everything inside it.
    torch.onnx.export(
        Logits().eval(),
        (torch.zeros(INTERFACE["pixel_values"]),),
        str(path),
        input_names=["pixel_values"],
        output_names=["logits"],
        opset_version=onnx_opset_version(),
        do_constant_folding=True,
        dynamo=False,
    )


def compare_outputs(reference, graph):
    """Compare the ONNX logits with PyTorch's on each seeded sample."""
    import torch

    session = open_session(graph)
    for seed in SEEDS:
        # Normalized images lie in about [-2.1, 2.6]. The samples cover that range.
        sample = np.random.RandomState(seed).uniform(-2.1, 2.6, INTERFACE["pixel_values"]).astype(np.float32)
        with torch.inference_mode():
            expected = reference(pixel_values=torch.from_numpy(sample)).logits.numpy()

        (actual,) = session.run(["logits"], {"pixel_values": sample})
        compare_logits(expected, actual, rtol=RTOL, atol=ATOL, min_class_agreement=MIN_CLASS_AGREEMENT)


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
