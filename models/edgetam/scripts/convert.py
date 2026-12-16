"""Convert EdgeTAM's pinned edgetam.pt into the four per-frame graphs surgery.py builds for the compiler.

The checkpoint holds the original facebookresearch/EdgeTAM state dict, which surgery.py's load_state renames to
transformers' EdgeTAM video model. Conversion then, in a temporary directory:

- exports the image encoder, which runs the RepViT backbone through timm, as transformers' get_image_features
  computes it: the 64x64 vision features and the two high-resolution features after the mask decoder's 1x1
  projections, for a 1024x1024 normalized RGB image;
- calls surgery.py's prepare_model on that export and the checkpoint, which adds the no-memory embedding to the
  image encoder and rebuilds the memory attention, mask decoder and memory encoder in PyTorch.

It checks the published image encoder against transformers' vision model with the no-memory embedding added, and the
other three graphs against transformers' modules with surgery.py's upstream_parity_errors, all on seeded inputs. Only
once every check passed are the graphs conversion.outputs in model.yaml declares moved into --output-dir.
"""

import argparse
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
from model_registry.conversion import conversion_outputs
from model_registry.dependencies import onnx_opset_version
from model_registry.fetch import Fetcher
from model_registry.model import load_model as load_metadata
from surgery import HIDDEN, INTERFACES, load_state, prepare_model, upstream_parity_errors

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "edgetam.pt"
IMAGE_SIZE = 1024
SEEDS = range(123, 126)
# The largest difference the export check accepts between the ONNX and transformers, relative to the output's range;
# it allows only for float32 accumulation order.
MAX_RELATIVE_ERROR = 1e-4
# convert.py runs before the compile scripts exist in its environment, so it keeps its own copy of the normalization
# calibration.py applies to frames.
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


def validate_source(source):
    declared = PurePosixPath(str(source.get("uri", ""))).name
    if declared != CHECKPOINT:
        raise ValueError(f"Expected the checkpoint file {CHECKPOINT}, model.yaml declares {declared!r}")


def image_encoder(state):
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


def seeded_image(seed):
    """A 1024x1024 RGB image of uniform pixels, normalized as the tracker normalizes frames."""
    rng = np.random.default_rng(seed)
    pixels = rng.uniform(0, 1, (1, 3, IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)
    return (pixels - IMAGENET_MEAN) / IMAGENET_STD


def export_image_encoder(encoder, output):
    import onnx
    import onnxsim
    import torch

    with torch.no_grad():
        torch.onnx.export(
            encoder,
            (torch.from_numpy(seeded_image(0)),),
            output,
            input_names=["image"],
            output_names=list(OUTPUTS),
            opset_version=onnx_opset_version(),
            dynamo=False,
        )
    # Fold only: onnxsim's graph optimizations turn MatMul+Add into Reshape+Gemm+Reshape, which the compiler
    # mishandles before an attention's head split.
    simplified, valid = onnxsim.simplify(onnx.load(output), perform_optimization=False)
    if not valid:
        raise RuntimeError("onnxsim could not validate the simplified image encoder")
    onnx.save(simplified, output)
    onnx.checker.check_model(output, full_check=True)
    return output


def image_encoder_error(encoder, state, path):
    """Fail unless the published image encoder's outputs equal transformers' on seeded images, with the no-memory
    embedding added to the vision features; return the largest difference, relative to each output's range."""
    import onnxruntime as ort
    import torch

    no_memory = state["no_memory_embedding"].reshape(1, HIDDEN, 1, 1).numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = list(INTERFACES["image_encoder"]["outputs"])
    largest = 0.0
    for seed in SEEDS:
        image = seeded_image(seed)
        with torch.no_grad():
            vision_features, *high_res_features = (value.numpy() for value in encoder(torch.from_numpy(image)))
        expected = [vision_features + no_memory, *high_res_features]
        actual = session.run(names, {"image": image})
        for name, reference, value in zip(names, expected, actual):
            error = float(np.abs(reference - value).max() / max(np.abs(reference).max(), 1e-6))
            if error > MAX_RELATIVE_ERROR:
                raise ValueError(f"seed {seed}: ONNX {name} differs from transformers' by {error:.2e} of its range")
            largest = max(largest, error)
    return largest


def parity_errors(encoder, state, graphs):
    """Compare every graph with transformers on seeded inputs; return each component's largest relative error."""
    return {
        "image_encoder": image_encoder_error(encoder, state, graphs["image_encoder"]),
        **upstream_parity_errors(state, graphs),
    }


def publish_outputs(graphs, output_dir):
    """Move the graphs, which must be exactly the declared conversion outputs, into a new output_dir."""
    names = conversion_outputs(MODEL_DIR)
    written = [path.name for path in graphs.values()]
    if written != names:
        raise ValueError(f"surgery.py wrote {written}, model.yaml declares the conversion outputs {names}")
    output_dir.mkdir()
    for path in graphs.values():
        path.rename(output_dir / path.name)


def convert(checkpoint, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        state = load_state(checkpoint)
        encoder = image_encoder(state)
        export = export_image_encoder(encoder, Path(temporary) / "image_encoder_export.onnx")
        graphs = prepare_model((export, checkpoint), Path(temporary) / "converted")
        errors = parity_errors(encoder, state, graphs)
        publish_outputs(graphs, output_dir)
    measured = ", ".join(f"{component} {error:.1e}" for component, error in errors.items())
    first_graph = output_dir / conversion_outputs(MODEL_DIR)[0]
    print(
        f"transformers/ONNX check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}, largest relative error "
        f"{measured}: {first_graph}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion", default="default", help="conversion entry in model.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    conversions = load_metadata(MODEL_DIR).get("conversion", {})
    if args.conversion not in conversions:
        parser.error(f"unknown conversion {args.conversion!r}; model.yaml declares: {', '.join(sorted(conversions))}")
    source = conversions[args.conversion]["source"]
    validate_source(source)
    path, *_ = Fetcher().fetch_source(source)
    convert(path, args.output_dir.resolve())


if __name__ == "__main__":
    main()
