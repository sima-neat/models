"""Export the MIT-licensed SuperPoint's forward pass, cut it at its raw heads with surgery.py, and check the converted
ONNX against upstream.

The weights and the PyTorch model come from rpautrat/SuperPoint at one commit: superpoint_v6_from_tf.pth and
superpoint_pytorch.py, which model.yaml pins as one file set. The initial export runs upstream's forward pass to its
dense score and unit-descriptor maps, and surgery.py cuts it back to the raw heads the package ships: the 65 keypoint
logits and 256 descriptor channels on the 80x60 grid. Upstream's own forward pass is the reference the cut ONNX is
checked against, through keypoints.decode.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/superpoint_open default build/superpoint_open/onnx

It writes build/superpoint_open/onnx/model.onnx and ends with

    Synthetic-input PyTorch/ONNX keypoint check passed with seeds 11-16, largest descriptor error
    <error>: .../build/superpoint_open/onnx/model.onnx
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from keypoints import (
    BORDER,
    DESCRIPTOR_SIZE,
    HEIGHT,
    KEYPOINT_THRESHOLD,
    NMS_RADIUS,
    WIDTH,
    synthetic_image,
)
from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from surgery import INPUT, INPUT_SHAPE, OUTPUTS, SOURCE_OUTPUT_SHAPES, prepare_model
from utils.convert_helpers import compare_with_reference, load_upstream, validate_export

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
# The export's interface, before surgery.py cuts it at the raw heads.
INTERFACE = {INPUT: INPUT_SHAPE, **SOURCE_OUTPUT_SHAPES}
SEEDS = range(11, 17)
SCORE_TOLERANCE = 1e-4
DESCRIPTOR_TOLERANCE = 1e-4


def convert(source: Path, output_dir: Path) -> Path:
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)
    upstream, model = load_model(source)

    with tempfile.TemporaryDirectory(prefix="superpoint_open-") as temporary:
        work = Path(temporary)
        export = export_model(upstream, model, work / "dense.onnx")
        validate_export(export, INTERFACE)

        # The conversion output is the export cut at its raw heads, which is the graph compile.py compiles.
        cut_graph = prepare_model(export, work / "graphs")
        max_error = compare_outputs(model, cut_graph)
        shutil.move(cut_graph, output_graph)

    print(
        f"Synthetic-input PyTorch/ONNX keypoint check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, "
        f"largest descriptor error {max_error:.1e}: {output_graph}"
    )

    return output_graph


def validate_source(source: dict) -> None:
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the upstream file set {SOURCE}, model.yaml declares {declared}")


def load_model(checkpoint: Path):
    """Return upstream's module, loaded from beside the checkpoint, and its SuperPoint with the weights."""
    import torch

    if torch.__version__.split("+")[0] != EXPORTER:
        raise RuntimeError(f"Expected torch {EXPORTER}, found {torch.__version__}")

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
            # batched_nms pools the [b, H, W] map as one unbatched image, while ONNX MaxPool needs the channel axis.
            scores = upstream.batched_nms(scores[:, None], self.model.conf.nms_radius)[:, 0]
            # Upstream writes -1 into the border rows and columns in place. A mask gives the same tensor.
            return torch.where(self.inside, scores, torch.full_like(scores, -1.0)), descriptors

    return Dense().eval()


def export_model(upstream, model, export: Path) -> Path:
    """Export upstream's dense forward pass to ONNX."""
    import torch

    with torch.inference_mode():
        torch.onnx.export(
            build_dense(upstream, model),
            torch.zeros(INPUT_SHAPE),
            str(export),
            input_names=[INPUT],
            output_names=list(SOURCE_OUTPUT_SHAPES),
            opset_version=onnx_opset_version(),
            do_constant_folding=True,
            dynamo=False,
        )

    return export


def compare_outputs(model, graph: Path) -> float:
    """Run the cut graph on each seeded image and require its decoded keypoints to match upstream's."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    errors = []

    for seed in SEEDS:
        image = synthetic_image(seed)
        logits, descriptors = session.run(OUTPUTS, {INPUT: image[None, None]})
        count, error = compare_with_reference(
            model,
            image,
            logits,
            descriptors,
            score_tolerance=SCORE_TOLERANCE,
            descriptor_tolerance=DESCRIPTOR_TOLERANCE,
        )
        errors.append(error)
        print(f"seed {seed}: {count} keypoints identical to upstream, descriptors within {error:.1e}")

    return max(errors)


def main() -> None:
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
