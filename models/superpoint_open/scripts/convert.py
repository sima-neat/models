"""Export the MIT-licensed SuperPoint's forward pass to its dense outputs and check them against upstream.

The weights and the PyTorch model come from rpautrat/SuperPoint at one commit: superpoint_v6_from_tf.pth and
superpoint_pytorch.py, which model.yaml pins as one file set. The exported graph takes one 640x480 grayscale image
in [0, 1] and runs upstream's forward pass as far as its outputs keep a fixed shape: the 640x480 keypoint score map
after softmax, NMS and border removal, and the unit-length 256-channel descriptor map on the 80x60 grid of 8x8 cells.
Upstream then keeps the pixels above its threshold, a data-dependent count, and samples the descriptors there;
keypoints.select_keypoints does both on the CPU. Upstream's own forward pass is the reference the export is checked
against. surgery.py cuts the graph back to the raw heads the package ships.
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
    KEYPOINT_THRESHOLD,
    NMS_RADIUS,
    WIDTH,
    select_keypoints,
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
    "scores": [1, HEIGHT, WIDTH],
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
    """Return upstream's module, loaded from beside the checkpoint, and its SuperPoint with the weights."""
    import torch

    upstream = load_upstream(Path(checkpoint).with_name(UPSTREAM_CODE))
    model = upstream.SuperPoint(**CONFIG)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return upstream, model.eval()


def build_dense(upstream, model):
    """Upstream's SuperPoint.forward up to its last fixed-shape tensors, with its own batched_nms.

    Returns the [1, H, W] score map after NMS with -1 on the border, and the unit [1, 256, H/8, W/8] descriptor map.
    """
    import torch
    import torch.nn.functional as F

    class Dense(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            inside = torch.zeros(1, HEIGHT, WIDTH, dtype=torch.bool)
            inside[:, BORDER:-BORDER, BORDER:-BORDER] = True
            self.register_buffer("inside", inside)

        def forward(self, image):
            features = self.model.backbone(image)
            descriptors = F.normalize(self.model.descriptor(features), p=2, dim=1)
            scores = F.softmax(self.model.detector(features), 1)[:, :-1]
            b, _, h, w = scores.shape
            stride = self.model.stride
            scores = scores.permute(0, 2, 3, 1).reshape(b, h, w, stride, stride)
            scores = scores.permute(0, 1, 3, 2, 4).reshape(b, h * stride, w * stride)
            # batched_nms pools the [b, H, W] map as one unbatched image; ONNX MaxPool needs the channel axis.
            scores = upstream.batched_nms(scores[:, None], self.model.conf.nms_radius)[:, 0]
            # Upstream writes -1 into the border rows and columns in place; a mask gives the same tensor.
            return torch.where(self.inside, scores, torch.full_like(scores, -1.0)), descriptors

    return Dense().eval()


def compare_with_reference(model, image, scores, descriptors):
    """Require the keypoints selected from the exported dense outputs to be upstream's, with its scores and
    descriptors."""
    import torch

    with torch.inference_mode():
        expected = model({"image": torch.from_numpy(image[None, None])})
    expected_keypoints = expected["keypoints"][0].numpy()
    threshold = model.conf.detection_threshold
    actual_keypoints, actual_scores, actual_descriptors = select_keypoints(scores[0], descriptors[0], threshold)
    count = len(expected_keypoints)
    if count == 0 or not np.array_equal(actual_keypoints, expected_keypoints):
        raise AssertionError(f"keypoints differ: {len(actual_keypoints)} selected, {count} from upstream")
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
    upstream, model = load_superpoint(source)
    with torch.inference_mode():
        torch.onnx.export(
            build_dense(upstream, model), torch.zeros(INPUT["image"]), str(output), input_names=list(INPUT),
            output_names=list(OUTPUTS), opset_version=onnx_opset_version(), do_constant_folding=True, dynamo=False,
        )
    validate_export(output)

    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    for seed in SEEDS:
        image = synthetic_image(seed)
        scores, descriptors = session.run(None, {"image": image[None, None]})
        count, error = compare_with_reference(model, image, scores, descriptors)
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
