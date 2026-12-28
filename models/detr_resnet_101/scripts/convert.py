"""Export DETR ResNet-101 from its Hugging Face checkpoint, rewrite it with surgery.py, and check ONNX against PyTorch.

See docs/getting-started.md for environment setup and conversion commands.
"""

import shutil
import tempfile
from pathlib import Path

from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import fold_constants, validate_export
from surgery import INPUT, INPUT_HEIGHT, INPUT_SHAPE, INPUT_WIDTH, SOURCE_OUTPUT_SHAPES, SOURCE_OUTPUTS, prepare_model
from utils.convert_helpers import (
    compare_with_export,
    compare_with_pytorch,
    synthetic_image,
    validate_config,
)

MODEL_DIR = Path(__file__).resolve().parents[1]

BACKBONE = "resnet101"
DILATION = False
SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json", "preprocessor_config.json"])
# Frozen batch norms keep no running counters, so the checkpoint's four downsample counters stay unused.
UNUSED_WEIGHTS = {f"model.backbone.model.layer{stage}.0.downsample.1.num_batches_tracked" for stage in range(1, 5)}
# Random images, and how far the rewritten graph may be from PyTorch on them.
SEEDS = range(123, 126)
RTOL, ATOL = 1e-3, 1e-3
# How far the rewritten graph may be from its export on normally distributed input. The rewrites change float32
# accumulation order: on ten COCO images the outputs stay below 5e-4 in the logits and 3e-5 in the box fractions, and
# every confident detection keeps its class.
EXPORT_SEED = 123
EXPORT_TOLERANCES = {"logits": 3e-3, "pred_boxes": 1e-3}


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)

    detector, processor = load_model(source.parent)
    # Tracing leaves the eager model returning different outputs, so the references come before the export.
    samples = [synthetic_image(processor, seed) for seed in SEEDS]
    expected = reference_outputs(detector, samples)

    with tempfile.TemporaryDirectory(prefix="detr_resnet_101-") as temporary:
        work = Path(temporary)
        export = export_model(detector, samples[0], work / "export.onnx")
        fold_constants(export, {INPUT: INPUT_SHAPE})
        validate_export(export, {INPUT: INPUT_SHAPE}, SOURCE_OUTPUT_SHAPES)

        # compile.py compiles the graph rewritten for the MLA and ending at the box logits, so that graph is the one
        # checked and published.
        rewritten_graph = prepare_model(export, work / "graphs")
        compare_with_export(export, rewritten_graph, seed=EXPORT_SEED, tolerances=EXPORT_TOLERANCES)
        compare_with_pytorch(expected, samples, rewritten_graph, rtol=RTOL, atol=ATOL)
        shutil.move(rewritten_graph, output_graph)

    print(f"Synthetic-input PyTorch/rewritten ONNX check passed for seeds {list(SEEDS)}: {output_graph}")

    return output_graph


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def load_model(directory):
    from transformers import AutoImageProcessor, DetrForObjectDetection

    validate_config(directory, backbone=BACKBONE, dilation=DILATION)
    processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True)
    detector, loading = DetrForObjectDetection.from_pretrained(
        directory,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if set(loading["unexpected_keys"]) != UNUSED_WEIGHTS or any(
        loading.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Checkpoint does not match the model: {loading}")

    return detector.cpu().float().eval(), processor


def reference_outputs(detector, samples):
    """Run PyTorch with an explicit all-ones pixel mask matching what the export derives from the input shape."""
    import torch

    mask = torch.ones(1, INPUT_HEIGHT, INPUT_WIDTH, dtype=torch.long)
    with torch.inference_mode():
        references = [detector(pixel_values=sample, pixel_mask=mask) for sample in samples]

    return [[result.logits.numpy(), result.pred_boxes.numpy()] for result in references]


def export_model(detector, sample, path):
    import torch

    class Wrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, value):
            result = self.model(pixel_values=value, return_dict=True)
            return result.logits, result.pred_boxes

    with torch.inference_mode():
        torch.onnx.export(
            Wrapper(detector),
            (sample,),
            str(path),
            input_names=[INPUT],
            output_names=SOURCE_OUTPUTS,
            opset_version=onnx_opset_version(),
            dynamo=False,
        )

    return path


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
