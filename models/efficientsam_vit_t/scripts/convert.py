"""Make EfficientSAM ViT-T's official encoder and decoder ONNX static with surgery.py and check both in ONNX Runtime.

See docs/getting-started.md for environment setup and conversion commands.
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
from calibration import prompt_inputs
from model_registry.conversion import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session
from surgery import COMPONENT_GRAPHS, COMPONENT_IDS, SOURCE_FILES, original_decode, original_decoder, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]
# The authors' files this conversion accepts: type, entrypoint and every fetched path.
SOURCE = ("file_set", SOURCE_FILES["image_encoder"], list(SOURCE_FILES.values()))
# Fixed seeds keep both checks repeatable. The encoder's tolerance is absolute: folding at the fixed input only
# precomputes constants and removes the no-op resize, so its embeddings differ by float32 rounding alone.
ENCODER_SEED = 0
ENCODER_TOLERANCE = 1e-3
DECODER_SEED = 1
# Relative to the output's range: the rewritten normalization sums in a different order than the original.
DECODER_TOLERANCE = 1e-3
# Prompts the decoder check runs on both graphs: (points, point types, (height, width)). They cover a box on square
# and landscape images, one click, a positive and a negative click, and all six points.
CHECK_PROMPTS = [
    ([(180.0, 140.0), (620.0, 760.0)], ["box_top_left", "box_bottom_right"], (1024, 1024)),
    ([(40.0, 30.0), (600.0, 420.0)], ["box_top_left", "box_bottom_right"], (480, 640)),
    ([(320.0, 240.0)], ["positive"], (480, 640)),
    ([(100.0, 700.0), (500.0, 200.0)], ["positive", "negative"], (900, 600)),
    (
        [(10.0, 20.0), (30.0, 40.0), (50.0, 60.0), (70.0, 80.0), (90.0, 99.0), (5.0, 9.0)],
        ["positive", "negative", "positive", "positive", "negative", "positive"],
        (100, 120),
    ),
]


def convert(source, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)
    # The graphs this conversion publishes, one per component: image_encoder.onnx and prompt_decoder.onnx.
    output_graphs = [output_dir / name for name in conversion_outputs(MODEL_DIR)]
    official = {component_id: source.parent / name for component_id, name in SOURCE_FILES.items()}

    with tempfile.TemporaryDirectory(prefix="efficientsam_vit_t-") as temporary:
        # The static graphs are the ones compile.py compiles, so they are checked and published.
        static_graphs = prepare_model(source, Path(temporary) / "graphs")
        encoder_difference = compare_encoder(official["image_encoder"], static_graphs["image_encoder"])
        decoder_difference = compare_decoder(official["prompt_decoder"], static_graphs["prompt_decoder"])

        for component_id, output_graph in zip(COMPONENT_IDS, output_graphs, strict=True):
            shutil.move(static_graphs[component_id], output_graph)

    print(
        f"Seeded ONNX Runtime checks against the official ONNX passed: encoder seed {ENCODER_SEED}, largest "
        f"difference {encoder_difference:.2e}; decoder seed {DECODER_SEED} on {len(CHECK_PROMPTS)} prompts, largest "
        f"difference {decoder_difference:.2e} of the output's range: {', '.join(str(path) for path in output_graphs)}"
    )

    return output_graphs


def validate_source(source):
    declared = (source.get("type"), source.get("entrypoint"), [item.get("path") for item in source.get("files", [])])
    if declared != SOURCE:
        raise ValueError(f"Expected the authors' ONNX file set {SOURCE}, model.yaml declares {declared}")


def compare_encoder(official, graph):
    """Compare the static encoder's embedding with the official encoder's on one seeded image in [0, 1], and return
    the largest difference."""
    shape = COMPONENT_GRAPHS["image_encoder"]["inputs"]["batched_images"]
    image = np.random.default_rng(ENCODER_SEED).uniform(0, 1, shape).astype(np.float32)
    expected, actual = (open_session(path).run(None, {"batched_images": image})[0] for path in (official, graph))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ENCODER_TOLERANCE)

    return float(np.max(np.abs(actual - expected)))


def compare_decoder(official, graph):
    """Compare the static decoder's masks and scores with the official decoder's on every check prompt and one seeded
    embedding, and return the largest difference relative to the output's range."""
    original, low_res = original_decoder(official)
    static = open_session(graph)
    names = [output.name for output in static.get_outputs()]
    shape = COMPONENT_GRAPHS["prompt_decoder"]["inputs"]["image_embeddings"]
    embeddings = np.random.default_rng(DECODER_SEED).normal(0, 1, shape).astype(np.float32)

    largest_difference = 0.0
    for points, types, size in CHECK_PROMPTS:
        expected = original_decode(original, embeddings, points, types, size)
        feeds = {"image_embeddings": embeddings, **prompt_inputs(points, types, size)}
        actual = dict(zip(names, static.run(None, feeds), strict=True))
        for name, reference in (("low_res_masks", expected[low_res]), ("iou_predictions", expected["iou_predictions"])):
            if actual[name].shape != reference.shape:
                raise ValueError(f"the static decoder's {name} has shape {actual[name].shape}, not {reference.shape}")
            difference = float(np.abs(actual[name] - reference).max()) / max(1.0, float(np.abs(reference).max()))
            if difference > DECODER_TOLERANCE:
                raise ValueError(f"the static decoder's {name} differs from the original for {types}: {difference:.2e}")
            largest_difference = max(largest_difference, difference)

    return largest_difference


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
