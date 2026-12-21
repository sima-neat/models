"""Convert EdgeTAM's pinned edgetam.pt into the four per-frame graphs surgery.py builds for the compiler.

The checkpoint holds the original facebookresearch/EdgeTAM state dict, whose tensors load_state renames to
transformers' EdgeTAM video model. Conversion then, in a temporary directory:

- exports the image encoder, which runs the RepViT backbone through timm, as transformers' get_image_features
  computes it: the 64x64 vision features and the two high-resolution features after the mask decoder's 1x1
  projections, for a 1024x1024 normalized RGB image;
- calls surgery.py's prepare_model on that export and the renamed tensors, which adds the no-memory embedding to the
  image encoder and rebuilds the memory attention, mask decoder and memory encoder in PyTorch.

It checks the published image encoder against transformers' vision model with the no-memory embedding added, and the
other three graphs against transformers' modules, all on seeded inputs. Only once every check passed are the graphs
conversion.outputs in model.yaml declares moved into --output-dir.

From the repository root, scripts/run_model_conversion.sh builds the pinned conversion environment and runs this
script in it with --conversion default:

    scripts/run_model_conversion.sh models/edgetam default build/edgetam/onnx

It writes image_encoder.onnx, memory_attention.onnx, mask_decoder.onnx and memory_encoder.onnx into
build/edgetam/onnx and prints

    transformers/ONNX check passed with seeds 123-125, largest relative error image_encoder ..., memory_attention ...,
    mask_decoder ..., memory_encoder ...: .../image_encoder.onnx
"""

import tempfile
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version
from model_utils.convert import fetch_source, parse_arguments
from surgery import HIDDEN, IMAGE_SIZE, edgetam_modules, prepare_model, seeded_inputs
from utils.convert_helpers import (
    REFERENCES,
    fold_constants,
    largest_relative_error,
    load_state,
    publish_outputs,
    seeded_image,
    validate_export,
)

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "edgetam.pt"
SEEDS = range(123, 126)
# The largest difference the checks accept between the ONNX and transformers, relative to the output's range. Both
# allow only for float32 accumulation order: the rewritten graphs measure about 1e-6.
IMAGE_ENCODER_MAX_ERROR = 1e-4
REWRITTEN_MAX_ERROR = 1e-3
# A copy of the normalization calibration.py applies to frames, so an edit of calibration.py reruns no conversion.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)
# transformers' EdgeTAM vision model: the RepViT M1 backbone through timm, with an FPN neck.
BACKBONE = {
    "model_type": "timm_wrapper",
    "architecture": "repvit_m1",
    "model_args": {"in_chans": 3, "features_only": True, "out_indices": [0, 1, 2, 3]},
}
VISION_PREFIX = "vision_encoder."
OUTPUTS = {
    "vision_features": [1, 256, 64, 64],
    "high_res_features_0": [1, 32, 256, 256],
    "high_res_features_1": [1, 64, 128, 128],
}


def convert(checkpoint, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        state = load_state(checkpoint)
        encoder = load_model(state)
        export = export_model(encoder, Path(temporary) / "image_encoder_export.onnx")

        graphs = prepare_model((export, state), Path(temporary) / "converted")
        for component, graph in graphs.items():
            validate_export(graph, component)
        errors = compare_outputs(encoder, state, graphs)

        publish_outputs(MODEL_DIR, graphs, output_dir)

    measured = ", ".join(f"{component} {error:.1e}" for component, error in errors.items())
    first_graph = output_dir / conversion_outputs(MODEL_DIR)[0]
    print(
        f"transformers/ONNX check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, largest relative error "
        f"{measured}: {first_graph}"
    )


def validate_source(source):
    declared = PurePosixPath(str(source.get("uri", ""))).name
    if declared != CHECKPOINT:
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared!r}")


def load_model(state):
    """transformers' EdgeTAM vision model with the mask decoder's projections of its two high-resolution levels."""
    import torch
    from transformers import EdgeTamVisionConfig, EdgeTamVisionModel

    class ImageEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = EdgeTamVisionModel(EdgeTamVisionConfig(backbone_config=BACKBONE))
            self.conv_s0 = torch.nn.Conv2d(256, 32, kernel_size=1)
            self.conv_s1 = torch.nn.Conv2d(256, 64, kernel_size=1)

        def forward(self, image):
            levels = self.vision(image, return_dict=True).fpn_hidden_states
            return levels[2], self.conv_s0(levels[0]), self.conv_s1(levels[1])

    encoder = ImageEncoder().eval()
    encoder.vision.load_state_dict(
        {key[len(VISION_PREFIX) :]: value for key, value in state.items() if key.startswith(VISION_PREFIX)},
        strict=True,
    )
    for name in ("conv_s0", "conv_s1"):
        getattr(encoder, name).load_state_dict(
            {part: state[f"mask_decoder.{name}.{part}"] for part in ("weight", "bias")}, strict=True
        )
    return encoder


def export_model(encoder, output):
    import torch

    with torch.no_grad():
        torch.onnx.export(
            encoder,
            (torch.from_numpy(seeded_image(0, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD)),),
            output,
            input_names=["image"],
            output_names=list(OUTPUTS),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    fold_constants(output)
    return output


def compare_outputs(encoder, state, graphs):
    """Compare every graph with transformers on seeded inputs, and return each component's largest relative error.

    The image encoder is compared with transformers' vision model, the other three with the modules they rewrite."""
    errors = {
        "image_encoder": largest_relative_error(
            graphs["image_encoder"],
            "image_encoder",
            partial(image_encoder_reference, encoder, state),
            {seed: {"image": seeded_image(seed, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD)} for seed in SEEDS},
            IMAGE_ENCODER_MAX_ERROR,
        )
    }

    modules, tensors = edgetam_modules(state)
    for component, reference in REFERENCES.items():
        errors[component] = largest_relative_error(
            graphs[component],
            component,
            partial(reference, modules, tensors),
            {seed: seeded_inputs(component, seed) for seed in SEEDS},
            REWRITTEN_MAX_ERROR,
        )

    return errors


def image_encoder_reference(encoder, state, inputs):
    """transformers' vision outputs, with the no-memory embedding that surgery.py adds to the vision features."""
    import torch

    vision_features, *high_res_features = encoder(torch.from_numpy(inputs["image"]))
    return [vision_features + state["no_memory_embedding"].reshape(1, HIDDEN, 1, 1), *high_res_features]


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
