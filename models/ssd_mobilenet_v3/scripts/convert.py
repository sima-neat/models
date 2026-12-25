"""Export SSD-MobileNet V3 from its TorchVision checkpoint and cut it at its raw heads.

See docs/getting-started.md for the conversion environment and command.
"""

import shutil
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
from model_registry.dependencies import onnx_opset_version, require_onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import fold_constants, open_session
from surgery import INPUT, INPUT_SHAPE, OUTPUTS, SOURCE_INPUTS, SOURCE_OUTPUTS, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
# Random normalized images in [-1, 1], and how far each raw head may be from PyTorch on them.
SEEDS = range(123, 133)
RTOL, ATOL = 1e-3, 1e-3


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix="ssd_mobilenet_v3-") as temporary:
        work = Path(temporary)
        detector = load_model(source)

        export = work / "export.onnx"
        export_model(detector, export)
        fold_constants(export)
        # The number of detections depends on the image, so the export has no static output shapes to validate.
        require_onnx_opset_version(onnx.load(export))

        # compile.py compiles the graph cut at its raw heads, so that graph is the one checked and published.
        cut_graph = prepare_model(export, work / "graphs")
        compare_outputs(detector, cut_graph)
        shutil.move(cut_graph, output_graph)

    print(f"Synthetic-input PyTorch/ONNX head check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}: {output_graph}")

    return output_graph


def validate_source(source):
    declared = (source.get("type"), PurePosixPath(str(source.get("uri", ""))).name)
    if declared != ("file", CHECKPOINT):
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared}")


def load_model(source):
    import torch
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large

    # Without weights_backbone=None, TorchVision downloads ImageNet weights that the checkpoint replaces.
    detector = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    detector.load_state_dict(torch.load(source, map_location="cpu", weights_only=True), strict=True)

    return detector.eval()


def export_model(detector, path):
    import torch

    class Detector(torch.nn.Module):
        """TorchVision's complete forward pass, with a batch in place of its list of images."""

        def __init__(self):
            super().__init__()
            self.detector = detector

        def forward(self, image):
            (detections,) = self.detector([image[0]])
            return tuple(detections[name] for name in SOURCE_OUTPUTS)

    sample = np.random.RandomState(SEEDS[0]).uniform(0, 1, INPUT_SHAPE).astype(np.float32)
    with torch.inference_mode():
        torch.onnx.export(
            Detector().eval(),
            (torch.from_numpy(sample),),
            str(path),
            input_names=SOURCE_INPUTS,
            output_names=SOURCE_OUTPUTS,
            opset_version=onnx_opset_version(),
            dynamo=False,
        )


def compare_outputs(detector, graph):
    import torch

    branches = (detector.head.regression_head, detector.head.classification_head)
    session = open_session(graph)

    for seed in SEEDS:
        sample = np.random.RandomState(seed).uniform(-1, 1, INPUT_SHAPE).astype(np.float32)
        with torch.inference_mode():
            features = list(detector.backbone(torch.from_numpy(sample)).values())
            # TorchVision's heads flatten and join these convolution outputs.
            expected = [
                predictor(feature).numpy()
                for branch in branches
                for predictor, feature in zip(branch.module_list, features, strict=True)
            ]

        actual = session.run(OUTPUTS, {INPUT: sample})
        for name, reference_head, head in zip(OUTPUTS, expected, actual, strict=True):
            np.testing.assert_allclose(head, reference_head, rtol=RTOL, atol=ATOL, err_msg=f"{name}, seed {seed}")


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
