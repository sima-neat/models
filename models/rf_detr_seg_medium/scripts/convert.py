"""Export RF-DETR Seg Medium from its Hugging Face checkpoint, check the ONNX against PyTorch, and split it into the
backbone and decoder graphs with surgery.py.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/rf_detr_seg_medium default build/rf_detr_seg_medium/onnx

It writes build/rf_detr_seg_medium/onnx/backbone.onnx and decoder.onnx and prints

    Synthetic-input PyTorch/ONNX check and split check passed: .../backbone.onnx, .../decoder.onnx
"""

import shutil
import tempfile
import types
from copy import deepcopy
from pathlib import Path

from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from surgery import IMAGE_SIZE, INPUT, OUTPUTS, PROPOSAL_COUNT, prepare_model
from utils.convert_helpers import (
    compare_split_with_export,
    compare_with_pytorch,
    fold_constants,
    synthetic_image,
    validate_config,
    validate_export,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
# The Hugging Face files this conversion accepts: type, entrypoint and every fetched path.
SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json", "preprocessor_config.json"])
# Synthetic inputs tried until PyTorch and ONNX Runtime select the same proposals in the same order.
SEEDS = range(123, 133)
# The largest relative and absolute difference accepted between PyTorch and the export.
EXPORT_TOLERANCE = 1e-3
# The split graphs may differ more. The rewrites change float32 rounding (accumulation order, folded GELU scales),
# and the decoder amplifies one-ulp backbone weight noise to about 1e-3.
SPLIT_TOLERANCE = 2e-3
# Rounding may swap the order of two proposals whose scores are at most this far apart.
TIED_SCORE_GAP = 1e-5
# The absolute tolerance of these outputs scales with their RMS, because mask logits reach about 100.
RMS_SCALED_OUTPUTS = ("masks",)


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    # The graphs this conversion publishes, one per component: backbone.onnx and decoder.onnx.
    output_graphs = [output_dir / name for name in conversion_outputs(MODEL_DIR)]

    torch.set_num_threads(4)
    torch.manual_seed(123)

    segmenter, processor = load_model(source.parent)
    reference = boxes_logits_and_masks(segmenter)
    samples = [synthetic_image(processor, seed) for seed in SEEDS]

    with tempfile.TemporaryDirectory(prefix="rf_detr_seg_medium-") as temporary:
        export = Path(temporary) / "export.onnx"
        export_model(with_fixed_position_encoding(reference), samples[0], export)
        fold_constants(export)
        validate_export(export)
        sample = compare_with_pytorch(
            reference,
            export,
            samples,
            tolerance=EXPORT_TOLERANCE,
            tied_score_gap=TIED_SCORE_GAP,
            rms_scaled_outputs=RMS_SCALED_OUTPUTS,
        )

        # surgery.py splits the export into the backbone and decoder graphs compile.py compiles. Run together, with
        # the CPU proposal selection between them, they must reproduce the export on the same image.
        split_graphs = prepare_model(export, Path(temporary) / "split")
        compare_split_with_export(
            export,
            *split_graphs,
            sample,
            tolerance=SPLIT_TOLERANCE,
            tied_score_gap=TIED_SCORE_GAP,
            rms_scaled_outputs=RMS_SCALED_OUTPUTS,
        )

        for split_graph, output_graph in zip(split_graphs, output_graphs, strict=True):
            shutil.move(split_graph, output_graph)

    names = ", ".join(str(path) for path in output_graphs)
    print(f"Synthetic-input PyTorch/ONNX check and split check passed: {names}")

    return output_graphs


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def load_model(directory):
    """Load the checkpoint and its image processor, requiring every weight to match the model."""
    from transformers import AutoImageProcessor, RfDetrForInstanceSegmentation

    validate_config(directory)
    processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True)
    segmenter, loading = RfDetrForInstanceSegmentation.from_pretrained(
        directory,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Checkpoint does not match the model: {loading}")

    return segmenter, processor


def boxes_logits_and_masks(segmenter):
    """Wrap the segmenter so that its forward pass takes the image and returns the boxes, class logits and masks."""
    import torch

    class Wrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, value):
            result = self.model(pixel_values=value, return_dict=True)
            return result.pred_boxes, result.logits, result.pred_masks

    return Wrapper(segmenter).cpu().float().eval()


def with_fixed_position_encoding(reference):
    """Copy the network with its positional encoding computed once for the shipped image size."""
    import torch

    prepared = deepcopy(reference)
    embeddings = [m for m in prepared.modules() if m.__class__.__name__ == "RfDetrDinov2Embeddings"]
    if len(embeddings) != 1:
        raise ValueError(f"Expected one positional-encoding module, found {len(embeddings)}")

    module = embeddings[0]
    with torch.no_grad():
        # One token per patch, as many as there are proposals, plus the class token.
        dummy = torch.zeros(1, PROPOSAL_COUNT + 1, module.position_embeddings.shape[-1])
        fixed = module.interpolate_pos_encoding(dummy, IMAGE_SIZE, IMAGE_SIZE)

    module.register_buffer("fixed_position_encoding", fixed.detach().clone())
    module.interpolate_pos_encoding = types.MethodType(lambda self, *args: self.fixed_position_encoding, module)

    return prepared


def export_model(prepared, sample, path):
    import torch

    with torch.inference_mode():
        torch.onnx.export(
            prepared,
            (sample,),
            str(path),
            input_names=[INPUT],
            output_names=OUTPUTS,
            opset_version=onnx_opset_version(),
            dynamo=False,
        )


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
