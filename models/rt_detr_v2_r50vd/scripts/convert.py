"""Export RT-DETRv2 R50vd from its Hugging Face checkpoint, split it with surgery.py, and check ONNX against PyTorch.

See docs/getting-started.md for environment setup and conversion commands.
"""

import shutil
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from surgery import IMAGE_SIZE, INPUT_SHAPE, MODEL_ID, OUTPUTS, prepare_model
from utils.convert_helpers import (
    METADATA,
    compare_split_with_export,
    compare_with_pytorch,
    validate_config,
    validate_export,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
# The Hugging Face files this conversion accepts: type, entrypoint and every fetched path.
SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json", "preprocessor_config.json"])
# How the decoder's deformable attention samples its value maps: bilinear grid_sample ("default"),
# or the rounded-index "discrete" sampling the RT-DETRv2 authors offer for deployment.
DECODER_METHOD = "default"
# Fixed synthetic inputs. Every one must select the same proposals in PyTorch and ONNX Runtime.
SEEDS = (123, 456, 789)
# The largest difference the PyTorch comparison accepts, in the proposal scores, the normalized boxes and the logits.
RTOL, ATOL = 1e-3, 1e-3
# How far the split may move each output. The bounded reference logits clip every decoder layer's reference. These
# bounds were set on 50 COCO val2017 images, where the clipping moved boxes by 1.6e-3 and logits by 4.0e-3 at most, on
# low-score queries. The check applies them to the seeded synthetic inputs.
SPLIT_ATOL = {"pred_boxes": 5e-3, "pred_logits": 1e-2}


def convert(source, output_dir):
    import torch

    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_graphs = [output_dir / name for name in conversion_outputs(MODEL_DIR)]

    torch.set_num_threads(4)
    torch.manual_seed(123)
    validate_config(source.parent)
    detector = load_model(source)
    reference = raw_outputs(detector)
    samples = [np.random.default_rng(seed).random(INPUT_SHAPE, dtype=np.float32) for seed in SEEDS]

    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-") as temporary:
        export = Path(temporary) / "export.onnx"
        export_model(with_fixed_positions(reference), samples[0], export)
        validate_export(export)
        compare_with_pytorch(reference, export, samples, rtol=RTOL, atol=ATOL)

        split_graphs = prepare_model(export, Path(temporary) / "split")
        split_errors = compare_split_with_export(export, *split_graphs, samples, rtol=0, atol=SPLIT_ATOL)

        output_dir.mkdir(parents=True)
        for split_graph, output_graph in zip(split_graphs, output_graphs, strict=True):
            shutil.move(split_graph, output_graph)

    names = ", ".join(str(path) for path in output_graphs)
    largest = ", ".join(f"{name} {error:.1e}" for name, error in split_errors.items())
    print(
        f"Synthetic-input PyTorch/ONNX check and split check passed with seeds {list(SEEDS)} "
        f"(largest split difference {largest}): {names}"
    )
    return output_graphs


def validate_source(source):
    actual = (
        source.get("type"),
        source.get("entrypoint"),
        [item.get("path") for item in source.get("files", [])],
    )
    if actual != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, got {actual}")


def load_model(source):
    """Load the checkpoint locally with the edition's decoder sampling method."""
    from transformers import RTDetrV2ForObjectDetection

    detector, loading = RTDetrV2ForObjectDetection.from_pretrained(
        source.parent,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
        decoder_method=DECODER_METHOD,
        output_loading_info=True,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Checkpoint does not match the model: {loading}")
    if detector.config.decoder_method != DECODER_METHOD:
        raise ValueError(f"Expected decoder_method {DECODER_METHOD!r}, got {detector.config.decoder_method!r}")
    return detector.cpu().float().eval()


def raw_outputs(detector):
    """Wrap the detector so that its forward pass takes the image and returns the raw boxes and class logits."""
    import torch

    class RawOutputs(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, value):
            result = self.model(pixel_values=value, return_dict=True)
            return (
                result.pred_boxes.reshape(OUTPUTS["pred_boxes"]),
                result.logits.reshape(OUTPUTS["pred_logits"]),
            )

    return RawOutputs(detector).eval()


def with_fixed_positions(reference):
    """Precompute positions for 640×640 to avoid float64 Sin/Cos operations unsupported by ONNX Runtime."""
    import torch

    class FixedPosition(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.register_buffer("value", value)

        def forward(self, width, height, device, dtype):
            return self.value

    prepared = deepcopy(reference)
    config = prepared.model.config
    for layer, index in zip(prepared.model.model.encoder.aifi, config.encode_proj_layers, strict=True):
        side = IMAGE_SIZE // config.feat_strides[index]
        value = layer.position_embedding(side, side, torch.device("cpu"), torch.float32)
        layer.position_embedding = FixedPosition(value.detach())
    return prepared


def export_model(prepared, sample, path):
    """Export the network to ONNX and stamp its output semantics."""
    import torch

    with torch.inference_mode():
        torch.onnx.export(
            prepared,
            (torch.from_numpy(sample),),
            str(path),
            input_names=["input"],
            output_names=list(OUTPUTS),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    model = onnx.load(path)
    onnx.helper.set_model_props(model, METADATA)
    onnx.save(model, path)


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
