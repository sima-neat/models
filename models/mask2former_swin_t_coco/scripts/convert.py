"""Convert Mask2Former Swin-T (COCO instance) from its pinned checkpoint into the graphs surgery.py builds for the
compiler.

The checkpoint is facebook/mask2former-swin-tiny-coco-instance, which transformers' Mask2Former loads. In a
temporary directory, surgery.py's prepare_model rebuilds the model for a fixed 384x384 input and exports one graph
per component. ONNX Runtime then runs the graphs on seeded images, each input taking the output of the same name,
and compares them with transformers' own modules:

- the backbone's graphs, on the image, with the Swin backbone's four feature maps;
- the pixel decoder's graphs, on transformers' feature maps, with its mask features and multi-scale features;
- the transformer decoder's graph, on transformers' pixel decoder outputs, with the class and mask logits.

The masked attention masks a key by the sign of a mask logit, so a logit within float rounding of 0 can be masked
in one implementation and not in the other, and through self-attention that moves every query's logits. The
transformer decoder's check therefore takes mask features scaled by MASK_SCALE: every mask logit scales with them,
which makes such a logit MASK_SCALE times rarer while the masked path is still compared. It compares what decoding
uses, each query's class and each mask pixel's sign.

Only once every check passed are the graphs conversion.outputs in model.yaml declares moved into --output-dir.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
from model_registry.conversion import conversion_outputs
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model
from surgery import COMPONENTS, IMAGE_SIZE, INTERFACES, STAGE_INPUT, load_checkpoint, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]

FILES = ("config.json", "model.safetensors")
EXPORTER = "5.16.1"
SEEDS = range(123, 126)
# PyTorch and ONNX Runtime threads. The order a sum runs in follows the thread count, and with it the rounding of a
# mask logit near 0.
THREADS = 4
# The largest difference the feature checks accept between a graph and transformers, absolute and relative.
TOLERANCE = 1e-3
MASK_SCALE = 100.0
# The share of queries that must pick transformers' class, and of mask pixels that must have its sign.
CLASS_AGREEMENT = 0.98
MASK_AGREEMENT = 0.9999
# The components of each part of the model.
BACKBONE, PIXEL_DECODER, TRANSFORMER_DECODER = (
    [component for component in COMPONENTS if component.startswith(part)]
    for part in ("backbone", "pixel_decoder", "transformer_decoder")
)


def validate_source(source):
    files = {item["path"] for item in source.get("files", [])}
    if source.get("type") != "file_set" or source.get("entrypoint") != "config.json" or files != set(FILES):
        raise ValueError(f"the source must be Mask2Former's {', '.join(FILES)}, opened at config.json")


def seeded_image(seed):
    """A smooth seeded image in the normalized range."""
    import torch

    noise = torch.from_numpy(np.random.RandomState(seed).uniform(-2.1, 2.6, (1, 3, 24, 24)).astype(np.float32))
    return torch.nn.functional.interpolate(noise, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear")


def run_components(sessions, components, tensors):
    """Run the components' graphs in order, each input taking the tensor of the same name. Returns every tensor by
    name, the given ones included."""
    tensors = dict(tensors)
    for component in components:
        interface = INTERFACES[component]
        feeds = {name: tensors[name] for name in interface["inputs"]}
        tensors.update(zip(interface["outputs"], sessions[component].run(list(interface["outputs"]), feeds)))
    return tensors


def largest_difference(expected, actual, name):
    """Fail unless the graph's tensor equals transformers' within TOLERANCE; return the largest difference."""
    np.testing.assert_allclose(actual, expected, rtol=TOLERANCE, atol=TOLERANCE, err_msg=name)
    return float(np.max(np.abs(actual - expected)))


def decision_agreement(expected, actual, decide, limit, name):
    """Fail unless the transformer decoder's logits lead to transformers' decisions; return the share that agree.

    The masked attention makes the logits discontinuous (see the module docstring): a flipped mask decision moves
    one query's logits, and self-attention spreads a smaller change to the others, by more than an element-wise
    tolerance allows on some CPUs. So the check is on what decoding uses. decide turns logits into decisions, of
    which at least limit must agree, and the typical relative difference must stay within TOLERANCE. A real export
    error moves far more.
    """
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError(f"unexpected or non-finite {name}: {actual.shape}, expected {expected.shape}")
    typical = float(np.median(np.abs(actual - expected) / (1 + np.abs(expected))))
    agreement = float(np.mean(decide(expected) == decide(actual)))
    if agreement < limit or typical > TOLERANCE:
        raise ValueError(f"{name}: agreement {agreement:.4%}, typical relative difference {typical:.2e}")
    return agreement


def compare_with_transformers(model, graphs):
    """Compare every graph with transformers' modules on seeded images (see the module docstring). Returns the
    largest feature difference of the backbone and of the pixel decoder, and the transformer decoder's lowest class
    and mask agreement."""
    import onnxruntime as ort
    import torch

    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    sessions = {
        component: ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
        for component, graph in graphs.items()
    }
    pixel_level = model.model.pixel_level_module
    # The backbone's outputs but the tensor its second component takes from its first: the four feature maps.
    feature_names = [name for component in BACKBONE for name in INTERFACES[component]["outputs"] if name != STAGE_INPUT]
    mask_features_name, tokens_name = INTERFACES[TRANSFORMER_DECODER[0]]["inputs"]
    measured = {"backbone": 0.0, "pixel decoder": 0.0, "class agreement": 1.0, "mask agreement": 1.0}
    for seed in SEEDS:
        image = seeded_image(seed)
        with torch.inference_mode():
            features = pixel_level.encoder(image).feature_maps
            decoded = pixel_level.decoder(list(features))
            mask_features = decoded.mask_features * MASK_SCALE
            reference = model.model.transformer_module(list(decoded.multi_scale_features), mask_features)
            class_logits = model.class_predictor(reference.intermediate_hidden_states[-1].transpose(0, 1))
        features = dict(zip(feature_names, (value.numpy() for value in features)))
        # The multi-scale features as the pixel decoder's tokens: one sequence, 1/32 to 1/8.
        tokens = np.concatenate(
            [scale.numpy().reshape(1, scale.shape[1], 1, -1) for scale in decoded.multi_scale_features], axis=3
        )

        backbone = run_components(sessions, BACKBONE, {"image": image.numpy()})
        for name, expected in features.items():
            difference = largest_difference(expected, backbone[name], f"backbone {name} (seed {seed})")
            measured["backbone"] = max(measured["backbone"], difference)
        pixel_decoder = run_components(sessions, PIXEL_DECODER, features)
        for name, expected in ((mask_features_name, decoded.mask_features.numpy()), (tokens_name, tokens)):
            difference = largest_difference(expected, pixel_decoder[name], f"pixel decoder {name} (seed {seed})")
            measured["pixel decoder"] = max(measured["pixel decoder"], difference)
        logits = run_components(
            sessions, TRANSFORMER_DECODER, {mask_features_name: mask_features.numpy(), tokens_name: tokens}
        )
        classes = decision_agreement(
            class_logits.numpy(),
            # [1, classes, 1, queries] as transformers' [1, queries, classes].
            logits["class_logits"][0, :, 0].T[None],
            lambda value: value.argmax(-1),
            CLASS_AGREEMENT,
            f"class logits (seed {seed})",
        )
        masks = decision_agreement(
            reference.masks_queries_logits[-1].numpy(),
            logits["mask_logits"],
            lambda value: value > 0,
            MASK_AGREEMENT,
            f"mask logits (seed {seed})",
        )
        measured["class agreement"] = min(measured["class agreement"], classes)
        measured["mask agreement"] = min(measured["mask agreement"], masks)
    return measured


def publish_outputs(graphs, output_dir):
    """Move the graphs, which must be exactly the declared conversion outputs, into a new output_dir."""
    names = conversion_outputs(MODEL_DIR)
    written = [path.name for path in graphs.values()]
    if written != names:
        raise ValueError(f"surgery.py wrote {written}, model.yaml declares the conversion outputs {names}")
    output_dir.mkdir()
    for path in graphs.values():
        path.rename(output_dir / path.name)


def convert(source, output_dir):
    import torch
    import transformers

    if transformers.__version__ != EXPORTER:
        raise RuntimeError(f"Expected transformers {EXPORTER}, found {transformers.__version__}")
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    torch.set_num_threads(THREADS)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{output_dir.name}-", dir=output_dir.parent) as temporary:
        graphs = prepare_model(source, Path(temporary) / "converted")
        measured = compare_with_transformers(load_checkpoint(source), graphs)
        publish_outputs(graphs, output_dir)
    first_graph = output_dir / conversion_outputs(MODEL_DIR)[0]
    print(
        f"transformers/ONNX check passed with seeds {SEEDS.start}-{SEEDS.stop - 1}: largest difference "
        f"{measured['backbone']:.1e} in the backbone's features and {measured['pixel decoder']:.1e} in the pixel "
        f"decoder's, transformer decoder agreement {measured['class agreement']:.2%} of classes and "
        f"{measured['mask agreement']:.4%} of mask pixels: {first_graph}"
    )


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
