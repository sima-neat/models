r"""Export the unmodified DA3-Small forward pass to ONNX at the shipped input shape, rewrite it for MLA with
surgery.py, and check the rewritten ONNX against the export and PyTorch.

Only static constant folding runs on the export; surgery.py owns all MLA-specific rewrites.
The Cartesian-product symbolic fills an unsupported PyTorch-to-ONNX export operator.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/depth_anything_3_small_1view_378x504 default \
        build/depth_anything_3_small_1view_378x504/onnx

It writes build/depth_anything_3_small_1view_378x504/onnx/model.onnx and prints

    Seeded-input PyTorch/ONNX depth and confidence check passed on 4 samples: .../model.onnx
"""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/convert.py

import shutil
import tempfile
from pathlib import Path

import numpy as np
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from preprocess import HEIGHT, MEAN, STD, WIDTH
from surgery import INPUTS, OUTPUT_SHAPES, OUTPUTS, prepare_model
from utils.convert_helpers import (
    cartesian_product,
    fold_constants,
    onnx_outputs,
    pytorch_outputs,
    sample_inputs,
    validate_config,
    validate_export,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
PRESET = "da3-small"
SOURCE = ("file_set", "model.safetensors", ["model.safetensors", "config.json"])
MISSING_KEYS = {f"head.scratch.output_conv2_aux.{level}.2.{name}" for level in (1, 2, 3) for name in ("weight", "bias")}
INTERFACE = {"image": [1, 3, HEIGHT, WIDTH], "depth": [1, 1, HEIGHT, WIDTH], "depth_conf": [1, 1, HEIGHT, WIDTH]}
# Random images in [0, 1], and how far each depth and confidence value may be from its reference.
SEEDS = range(123, 126)
RTOL, ATOL = 1e-3, 1e-3


def convert(source: Path, output_dir: Path) -> Path:
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    (filename,) = conversion_outputs(MODEL_DIR)
    output_graph = output_dir / filename
    torch.set_num_threads(4)

    upstream = single_view(load_model(source.parent))
    samples = sample_inputs(SEEDS, HEIGHT, WIDTH, MEAN, STD)
    references = pytorch_outputs(upstream, samples)

    with tempfile.TemporaryDirectory(prefix="depth-anything-3-") as temporary:
        export = Path(temporary) / "export.onnx"
        export_model(upstream, samples[0], export)
        fold_constants(export)
        validate_export(export, INTERFACE)

        # The conversion output is the export rewritten for MLA, which is the graph compile.py compiles.
        rewritten_graph = prepare_model(export, Path(temporary) / "graphs")
        rewritten = onnx_outputs(rewritten_graph, samples, INPUTS, OUTPUTS)
        compare_outputs(onnx_outputs(export, samples, INPUTS, OUTPUTS), rewritten)
        compare_outputs(references, rewritten)
        shutil.move(rewritten_graph, output_graph)

    print(f"Seeded-input PyTorch/ONNX depth and confidence check passed on {len(samples)} samples: {output_graph}")

    return output_graph


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the file set {SOURCE}, model.yaml declares {declared}")


def load_model(directory):
    """Build the package's DA3-Small preset and load the checkpoint files in directory into it."""
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY
    from safetensors.torch import load_file

    config = load_config(MODEL_REGISTRY[PRESET])
    validate_config(directory, PRESET, config)
    network = create_object(config).eval()
    state = load_file(directory / "model.safetensors")
    if not all(key.startswith("model.") for key in state):
        raise ValueError("Expected the mixin's model. prefix on every checkpoint tensor")
    loaded = network.load_state_dict({key.removeprefix("model."): value for key, value in state.items()}, strict=False)
    if loaded.unexpected_keys or set(loaded.missing_keys) != MISSING_KEYS:
        raise ValueError(f"Unexpected checkpoint keys: {loaded}")
    return network


def single_view(network):
    """Wrap the network so it takes one image and returns its depth and confidence maps."""
    import torch

    class Upstream(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, image):
            result = self.model(image[:, None], ref_view_strategy="first")
            return result.depth, result.depth_conf

    return Upstream(network).eval()


def export_model(upstream, sample, path):
    """Export the unmodified forward pass, with an ONNX form of the operator PyTorch cannot export."""
    import torch

    with torch.inference_mode():
        torch.onnx.register_custom_op_symbolic("aten::cartesian_prod", cartesian_product, onnx_opset_version())
        try:
            torch.onnx.export(
                upstream,
                (torch.from_numpy(sample),),
                str(path),
                opset_version=onnx_opset_version(),
                input_names=["image"],
                output_names=["depth", "depth_conf"],
                dynamo=False,
            )
        finally:
            torch.onnx.unregister_custom_op_symbolic("aten::cartesian_prod", onnx_opset_version())


def compare_outputs(references, outputs):
    """Require each sample's maps to have the declared shape and finite values close to the reference's."""
    for expected, actual in zip(references, outputs, strict=True):
        for name, reference, candidate in zip(OUTPUTS, expected, actual, strict=True):
            if not list(reference.shape) == list(candidate.shape) == OUTPUT_SHAPES[name]:
                raise ValueError(f"unexpected {name} shape: {candidate.shape} vs {reference.shape}")
            if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
                raise ValueError(f"non-finite {name}")

            np.testing.assert_allclose(candidate, reference, rtol=RTOL, atol=ATOL, err_msg=name)


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
