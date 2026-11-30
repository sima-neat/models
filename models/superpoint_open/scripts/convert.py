"""Export the MIT-licensed SuperPoint up to its raw heads and check ONNX plus the CPU decode against upstream.

The weights and the PyTorch model come from rpautrat/SuperPoint at one commit: superpoint_v6_from_tf.pth and
superpoint_pytorch.py, which model.yaml pins as one file set. The exported graph takes one 640x480 grayscale image
in [0, 1] and returns the 65 keypoint logits and the 256 descriptor channels before L2 normalization, both on the
80x60 grid of 8x8 cells, the interface of models/superpoint. The application decodes them on the CPU, or with Neat's
SuperPoint decoder; keypoints.py is the reference decode. Upstream's own forward pass, which decodes on the GPU or
CPU in PyTorch, is the reference the export is checked against.
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import onnx
from keypoints import (
    BORDER,
    CELL,
    DESCRIPTOR_SIZE,
    HEIGHT,
    KEYPOINT_CHANNELS,
    KEYPOINT_THRESHOLD,
    NMS_RADIUS,
    WIDTH,
    decode,
    synthetic_image,
)
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "superpoint_v6_from_tf.pth"
UPSTREAM_CODE = "superpoint_pytorch.py"
SOURCE = ("file_set", CHECKPOINT, [CHECKPOINT, UPSTREAM_CODE])
EXPORTER = "2.8.0"
# superpoint_pytorch.py's SuperPoint defaults, written out so a change upstream cannot move the reference decode.
CONFIG = {
    "nms_radius": NMS_RADIUS,
    "max_num_keypoints": None,
    "detection_threshold": KEYPOINT_THRESHOLD,
    "remove_borders": BORDER,
    "descriptor_dim": DESCRIPTOR_SIZE,
    "channels": [64, 64, 128, 128, 256],
}
INPUT = {"image": [1, 1, HEIGHT, WIDTH]}
OUTPUTS = {
    "logits": [1, KEYPOINT_CHANNELS, HEIGHT // CELL, WIDTH // CELL],
    "descriptors": [1, DESCRIPTOR_SIZE, HEIGHT // CELL, WIDTH // CELL],
}
INTERFACE = {**INPUT, **OUTPUTS}
SEEDS = range(11, 17)
SCORE_TOLERANCE = 1e-4
DESCRIPTOR_TOLERANCE = 1e-4


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the upstream file set {SOURCE}, model.yaml declares {declared}")


def validate_export(path):
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)
    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(INTERFACE):
        raise ValueError(f"Expected inputs and outputs {list(INTERFACE)}")
    for value in values:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != INTERFACE[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def load_upstream(code):
    """Import upstream's superpoint_pytorch.py from the fetched file set."""
    spec = importlib.util.spec_from_file_location("superpoint_pytorch", code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_superpoint(checkpoint):
    """Return upstream's SuperPoint with the checkpoint's weights; the code sits beside the checkpoint."""
    import torch

    model = load_upstream(Path(checkpoint).with_name(UPSTREAM_CODE)).SuperPoint(**CONFIG)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def build_heads(model):
    """SuperPoint's backbone and its two heads up to their last batch norms, the graph the MPK runs.

    Upstream applies softmax to the logits and L2-normalizes the descriptors next; the decode does both.
    """
    import torch

    class Heads(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = model.backbone
            self.detector = model.detector
            self.descriptor = model.descriptor

        def forward(self, image):
            features = self.backbone(image)
            return self.detector(features), self.descriptor(features)

    return Heads().eval()


def compare_with_reference(model, image, logits, descriptors):
    """Require the decode of the exported heads to give upstream's keypoints, scores and descriptors."""
    import torch

    with torch.inference_mode():
        expected = model({"image": torch.from_numpy(image[None, None])})
    expected_keypoints = expected["keypoints"][0].numpy()
    threshold = model.conf.detection_threshold
    actual_keypoints, actual_scores, actual_descriptors = decode(logits[0], descriptors[0], threshold)
    count = len(expected_keypoints)
    if count == 0 or not np.array_equal(actual_keypoints, expected_keypoints):
        raise AssertionError(f"keypoints differ: {len(actual_keypoints)} decoded, {count} from upstream")
    np.testing.assert_allclose(actual_scores, expected["keypoint_scores"][0].numpy(), rtol=SCORE_TOLERANCE, atol=1e-6)
    error = float(np.abs(actual_descriptors - expected["descriptors"][0].numpy()).max())
    if error > DESCRIPTOR_TOLERANCE:
        raise AssertionError(f"descriptors differ by up to {error:.2e}")
    return count, error


def convert(source, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    output = output_dir / "model.onnx"
    import onnxruntime as ort
    import torch

    if torch.__version__.split("+")[0] != EXPORTER:
        raise RuntimeError(f"Expected torch {EXPORTER}, found {torch.__version__}")
    torch.set_num_threads(4)
    model = load_superpoint(source)
    with torch.inference_mode():
        torch.onnx.export(
            build_heads(model), torch.zeros(INPUT["image"]), str(output), input_names=list(INPUT),
            output_names=list(OUTPUTS), opset_version=onnx_opset_version(), do_constant_folding=True, dynamo=False,
        )
    validate_export(output)

    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    for seed in SEEDS:
        image = synthetic_image(seed)
        logits, descriptors = session.run(None, {"image": image[None, None]})
        count, error = compare_with_reference(model, image, logits, descriptors)
        print(f"seed {seed}: {count} keypoints identical to upstream, descriptors within {error:.1e}")
    print(f"Synthetic-input PyTorch/ONNX keypoint check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}: {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion", default="default", help="conversion entry in model.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    conversions = load_and_validate_model(MODEL_DIR).get("conversion", {})
    if args.conversion not in conversions:
        parser.error(f"unknown conversion {args.conversion!r}; model.yaml declares: {', '.join(sorted(conversions))}")
    source = conversions[args.conversion]["source"]
    validate_source(source)
    path, *_ = Fetcher().fetch_source(source)
    convert(path, args.output_dir.resolve())


if __name__ == "__main__":
    main()
