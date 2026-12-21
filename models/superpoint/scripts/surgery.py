"""Export SuperPoint's encoder and its two heads up to their last convolutions, the graph the MPK runs.

convert.py calls prepare_model and load_superpoint; compile.py, utils/compile_helpers.py and baseline_accuracy.py
import the graph interface constants from here.

transformers' SuperPoint goes on to softmax, NMS, border removal and descriptor sampling, whose output shapes depend
on the image. The package keeps the tensors before those steps, the 65 keypoint logits and the 256 descriptor
channels before L2 normalization on the 80x60 grid of 8x8 cells, because the application decodes them itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from keypoints import (
    BORDER,
    CELL,
    DESCRIPTOR_SIZE,
    HEIGHT,
    KEYPOINT_CHANNELS,
    KEYPOINT_THRESHOLD,
    NMS_RADIUS,
    WIDTH,
)
from model_registry.dependencies import onnx_opset_version

EXPORTER = "4.57.1"
# SuperPointConfig of magic-leap-community/superpoint, written out so conversion needs only the weights.
CONFIG = {
    "encoder_hidden_sizes": [64, 64, 128, 128],
    "decoder_hidden_size": 256,
    "keypoint_decoder_dim": KEYPOINT_CHANNELS,
    "descriptor_decoder_dim": DESCRIPTOR_SIZE,
    "keypoint_threshold": KEYPOINT_THRESHOLD,
    "max_keypoints": -1,
    "nms_radius": NMS_RADIUS,
    "border_removal_distance": BORDER,
}
INPUT = "image"
INPUT_SHAPE = [1, 1, HEIGHT, WIDTH]
GRID = [HEIGHT // CELL, WIDTH // CELL]
OUTPUT_SHAPES = {"logits": [1, KEYPOINT_CHANNELS, *GRID], "descriptors": [1, DESCRIPTOR_SIZE, *GRID]}
OUTPUTS = list(OUTPUT_SHAPES)


def prepare_model(checkpoint: Path, output_dir: Path) -> Path:
    """Export the checkpoint's raw heads to output_dir and return the ONNX graph."""
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "superpoint_heads.onnx"
    heads = build_heads(load_superpoint(checkpoint))

    with torch.inference_mode():
        torch.onnx.export(
            heads,
            torch.zeros(INPUT_SHAPE),
            str(path),
            input_names=[INPUT],
            output_names=OUTPUTS,
            opset_version=onnx_opset_version(),
            do_constant_folding=True,
            dynamo=False,
        )

    return path


def load_superpoint(checkpoint: Path) -> Any:
    """Return transformers' SuperPoint with the checkpoint's weights."""
    import transformers
    from safetensors.torch import load_file
    from transformers import SuperPointConfig, SuperPointForKeypointDetection

    if transformers.__version__ != EXPORTER:
        raise RuntimeError(f"Expected transformers {EXPORTER}, found {transformers.__version__}")

    model = SuperPointForKeypointDetection(SuperPointConfig(**CONFIG))
    model.load_state_dict(load_file(str(checkpoint)), strict=True)

    return model.eval()


def build_heads(model: Any) -> Any:
    """SuperPoint's encoder and its two heads up to their last convolutions, the graph the MPK runs."""
    import torch

    class Heads(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = model.encoder
            self.keypoints = model.keypoint_decoder
            self.descriptors = model.descriptor_decoder

        def forward(self, image):
            encoded = self.encoder(image, return_dict=False)[0]
            logits = self.keypoints.conv_score_b(torch.relu(self.keypoints.conv_score_a(encoded)))
            descriptors = self.descriptors.conv_descriptor_b(torch.relu(self.descriptors.conv_descriptor_a(encoded)))

            return logits, descriptors

    return Heads().eval()
