"""Export the pinned D-FINE Nano checkpoint to static, raw-box/raw-logit ONNX, check it against PyTorch, and split it
into the backbone and decoder graphs with surgery.py.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/dfine_n default build/dfine_n/onnx

It writes build/dfine_n/onnx/backbone.onnx and decoder.onnx and prints

    Synthetic-input PyTorch/ONNX check and split check passed: .../backbone.onnx, .../decoder.onnx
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
    REFINEMENT,
    compare_split_with_export,
    compare_with_pytorch,
    validate_config,
    validate_export,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
# The Hugging Face files this conversion accepts: type, entrypoint and every fetched path.
SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json", "preprocessor_config.json"])
# Fixed synthetic inputs. Every one must select the same proposals in PyTorch and ONNX Runtime.
SEEDS = (123, 456, 789)
# The largest difference either comparison accepts, in the proposal scores, the normalized boxes and the logits.
RTOL, ATOL = 1e-3, 1e-3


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
        compare_split_with_export(export, *split_graphs, samples, rtol=RTOL, atol=ATOL)

        output_dir.mkdir(parents=True)
        for split_graph, output_graph in zip(split_graphs, output_graphs, strict=True):
            shutil.move(split_graph, output_graph)

    names = ", ".join(str(path) for path in output_graphs)
    print(f"Synthetic-input PyTorch/ONNX check and split check passed: {names}")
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
    """Load the checkpoint locally and check the refinement values stored in its weights."""
    from transformers import DFineForObjectDetection

    detector, loading = DFineForObjectDetection.from_pretrained(
        source.parent,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Checkpoint does not match the model: {loading}")
    decoder = detector.model.decoder
    effective = {"reg_scale": float(decoder.reg_scale.item()), "up": float(decoder.up.item())}
    if effective != REFINEMENT:
        raise ValueError(f"Unexpected checkpoint refinement parameters: {effective}")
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
