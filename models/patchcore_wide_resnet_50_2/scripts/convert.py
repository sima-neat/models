"""Build PatchCore's Wide ResNet-50-2 patch feature extractor with surgery.py from its pinned timm checkpoint, and
check the exported graph against timm's network and anomalib's feature embedding.

See docs/getting-started.md for conversion setup and commands. The reference is independent of surgery.py's network:
timm's wide_resnet50_2 with features_only, which is how anomalib's TimmFeatureExtractor reads layer2 and layer3,
followed by the pooling, upsampling and concatenation of anomalib's PatchcoreModel. model.onnx moves into --output-dir
only once its output matches the reference on every seeded input.
"""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session, synthetic_input
from surgery import INPUT, INTERFACE, OUTPUTS, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]
ARCHITECTURE = "wide_resnet50_2"
CLASSES = 1000
SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json"])
# torchvision's IMAGENET1K_V1, the weights the Apps example names, published by timm under this tag.
WEIGHTS_TAG = "tv_in1k"
# Standard-normal inputs the export is compared with the reference on.
SEEDS = range(123, 127)
# The float32 export and PyTorch differ only in operation order. On the seeded inputs the features reach 1.33 and the
# largest difference is 6e-7; the tolerance leaves room for another CPU's kernels.
TOLERANCE = 1e-4


def convert(source, output_dir):
    import torch

    validate_config(source.parent)
    output_dir.mkdir(parents=True, exist_ok=False)
    output_graph = output_dir / "model.onnx"
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_DIR.name}-") as temporary:
        graph = prepare_model(source, Path(temporary))
        difference = compare_graph_with_reference(reference_features(source), graph)
        # Only a graph that passed the check reaches the output directory.
        shutil.move(graph, output_graph)
    print(
        f"timm and anomalib check passed on {len(SEEDS)} synthetic inputs, largest difference {difference:.2e}: "
        f"{output_graph}"
    )
    return output_graph


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the Hugging Face file set {SOURCE}, model.yaml declares {declared}")


def validate_config(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    declared = (config.get("architecture"), config.get("num_classes"), config.get("pretrained_cfg", {}).get("tag"))
    if declared != (ARCHITECTURE, CLASSES, WEIGHTS_TAG):
        raise ValueError(f"config.json declares {declared}, expected {(ARCHITECTURE, CLASSES, WEIGHTS_TAG)}")


def reference_features(source):
    """timm's layer2 and layer3 maps, pooled, upsampled and concatenated as anomalib's PatchcoreModel does."""
    import timm
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    network = timm.create_model(ARCHITECTURE, pretrained=False, num_classes=CLASSES)
    # strict=True raises on any missing or unexpected weight.
    network.load_state_dict(load_file(source), strict=True)
    extractor = timm.create_model(ARCHITECTURE, pretrained=False, features_only=True, out_indices=(2, 3))
    extractor.load_state_dict(network.state_dict(), strict=False)
    extractor.eval()
    pool = torch.nn.AvgPool2d(3, 1, 1)

    def run(pixel_values):
        layer2, layer3 = (pool(feature) for feature in extractor(pixel_values))
        layer3 = F.interpolate(layer3, size=layer2.shape[-2:], mode="bilinear")
        return torch.cat((layer2, layer3), 1)

    return run


def compare_graph_with_reference(reference, graph):
    """Run the reference and the graph on each seeded input; return the largest absolute difference."""
    import torch

    session = open_session(graph)
    differences = []
    for seed in SEEDS:
        sample = synthetic_input(seed, INTERFACE[INPUT])
        with torch.inference_mode():
            expected = reference(torch.from_numpy(sample)).numpy()
        (actual,) = session.run(list(OUTPUTS), {INPUT: sample})
        differences.append(compare_outputs(expected, actual))
    return max(differences)


def compare_outputs(expected, actual):
    """Return the largest absolute difference, failing on a shape change, a non-finite value or a mismatch."""
    if expected.shape != actual.shape or list(actual.shape) != INTERFACE[OUTPUTS[0]]:
        raise ValueError(f"Unexpected shape for {OUTPUTS[0]}: {actual.shape}, expected {INTERFACE[OUTPUTS[0]]}")
    if not np.isfinite(actual).all():
        raise ValueError(f"Non-finite {OUTPUTS[0]}")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=TOLERANCE, err_msg=OUTPUTS[0])
    return float(np.abs(actual - expected).max())


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
