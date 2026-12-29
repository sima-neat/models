"""Assemble EfficientSAM3 RepViT-M, rewrite it with surgery.py and export its text encoder and image model.

The fine-tuned student (efficientsam3_ft) supplies the image encoder, and the Stage 1 checkpoint supplies SAM 3's
text encoder. The fusion encoder, decoder and heads are the same weights in both. The student's own MobileCLIP-S0
text encoder is not used.

See docs/getting-started.md for environment setup and conversion commands.
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
from model_registry.conversion import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from model_utils.onnx_graph import open_session, validate_export
from prompt_inputs import one_hot, pack_text, tokenize
from surgery import (
    COMPONENTS,
    IMAGE_SIZE,
    INPUTS,
    OUTPUTS,
    TOKENIZER_FILE,
    UPSTREAM_GRID,
    position_encoding,
    prepare_model,
)
from utils.convert_helpers import (
    CONFIDENT,
    build_upstream,
    check_layout,
    check_tokenizer,
    detector_weights,
    differences,
    upstream_outputs,
)

MODEL_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT = "efficient_sam3_repvit_m.pt"
STUDENT = "efficientsam3_repvit.pt"
# The pinned CLIP tokenizer, fetched beside the checkpoints.
SOURCE_FILES = {CHECKPOINT, STUDENT, TOKENIZER_FILE}

# Seeded noise images, each with a prompt of one to three word pieces, and a drawn ball. Upstream finds nothing in the
# noise. It scores the ball far above CONFIDENT, which the two *_confident tolerances need.
DRAWN_BALL = "drawn ball"
CASES = (
    (123, "person"),
    (123, "traffic light"),
    (124, "fire hydrant"),
    (124, "giraffe"),
    (DRAWN_BALL, "red ball"),
)
# Fused and reordered float32 sums change rounding only, and a wrong rewrite moves values by O(1). Six refinement
# layers amplify that rounding in queries the model rejects, so boxes and masks are bounded relative to their scale
# over all queries, and absolutely over the queries upstream scores at 0.05 or more.
TOLERANCES = {
    "text_features": 1e-3,
    "scores": 1e-3,
    "boxes_relative": 1e-3,
    "masks_relative": 1e-3,
    "boxes_px_confident": 0.1,
    "mask_logits_confident": 0.05,
}


def convert(source, output_dir):
    import torch

    output_dir.mkdir(parents=True, exist_ok=False)
    output_files = [output_dir / name for name in conversion_outputs(MODEL_DIR)]
    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory(prefix=f"{MODEL_DIR.name}-") as temporary, torch.inference_mode():
        work = Path(temporary)
        tokenizer = source.parent / TOKENIZER_FILE
        upstream = load_model(source, work)
        state = upstream.state_dict()

        # The rewrites must reproduce upstream at its own grid before the grid changes.
        largest = compare_with_upstream(upstream, state, tokenizer)
        del upstream

        graphs = prepare_model(state, work / "graphs")
        for component in COMPONENTS:
            validate_export(graphs[component], INPUTS[component], OUTPUTS[component])
        compare_with_pytorch(state, graphs, tokenizer)

        shutil.copyfile(tokenizer, work / "graphs" / TOKENIZER_FILE)
        for output_file in output_files:
            shutil.move(work / "graphs" / output_file.name, output_file)

    print(
        f"Upstream check at grid {UPSTREAM_GRID} and ONNX Runtime check of the exported graphs passed on "
        f"{len(CASES)} cases, largest score difference from upstream {largest['scores']:.2e}: {output_files[0]}"
    )

    return output_files


def validate_source(source):
    files = {item["path"] for item in source.get("files", [])}
    if source.get("type") != "file_set" or source.get("entrypoint") != CHECKPOINT or files != SOURCE_FILES:
        raise ValueError(f"the source must be {CHECKPOINT} with {STUDENT} and the CLIP {TOKENIZER_FILE}")


def load_model(source, work):
    """Return the upstream FP32 model, every weight loaded from the two checkpoints."""
    import torch

    merges = check_tokenizer(source.parent / TOKENIZER_FILE, work)
    upstream = build_upstream(merges, UPSTREAM_GRID)
    checkpoints = [
        torch.load(path, map_location="cpu", weights_only=True, mmap=True)["model"]
        for path in (source, source.parent / STUDENT)
    ]
    missing, unexpected = upstream.load_state_dict(detector_weights(*checkpoints), strict=False)
    if missing or unexpected:
        raise ValueError(f"the checkpoints do not match the model: missing={missing}, unexpected={unexpected}")
    check_layout(upstream)

    return upstream.eval()


def compare_with_upstream(upstream, state, tokenizer):
    """Compare the rewritten PyTorch modules with the upstream model at the upstream grid."""
    import torch
    from image_model import ImageModel
    from text_encoder import TextEncoder

    encoding = upstream.backbone.vision_backbone.position_encoding(torch.zeros(1, 256, UPSTREAM_GRID, UPSTREAM_GRID))
    torch.testing.assert_close(position_encoding(UPSTREAM_GRID), encoding, rtol=0, atol=0)

    modules = pytorch_runner(TextEncoder(state), ImageModel(state, UPSTREAM_GRID))

    return compare_outputs(lambda pixels, prompt, _: upstream_outputs(upstream, pixels, prompt), modules, tokenizer)


def compare_with_pytorch(state, graphs, tokenizer):
    """Compare the exported graphs with the rewritten PyTorch modules at the deployment grid."""
    from image_model import ImageModel
    from text_encoder import TextEncoder

    sessions = {component: open_session(graphs[component]) for component in COMPONENTS}

    def run_onnx(pixels, prompt, tokens):
        (features,) = sessions["text_encoder"].run(None, {"token_one_hot": one_hot(tokens)})
        feeds = {"pixel_values": pixels, "text": pack_text(features, tokens)}

        return features, *sessions["image_model"].run(None, feeds)

    return compare_outputs(pytorch_runner(TextEncoder(state), ImageModel(state)), run_onnx, tokenizer)


def pytorch_runner(text_encoder, image_model):
    import torch

    def run(pixels, prompt, tokens):
        features = text_encoder(torch.from_numpy(one_hot(tokens))).numpy()
        outputs = image_model(torch.from_numpy(pixels), torch.from_numpy(pack_text(features, tokens)))

        return features, *(output.numpy() for output in outputs)

    return run


def compare_outputs(reference, candidate, tokenizer):
    """Run every case through both models and return the largest differences, failing beyond TOLERANCES."""
    largest, best_score = dict.fromkeys(TOLERANCES, 0.0), 0.0
    for image, prompt in CASES:
        pixels, tokens = case_pixels(image), tokenize(prompt, tokenizer)
        expected, actual = reference(pixels, prompt, tokens), candidate(pixels, prompt, tokens)
        for name, value in differences(expected, actual, len(tokens)).items():
            if not value <= TOLERANCES[name]:
                raise ValueError(f"{prompt!r}: {name} differs by {value:.2e}, more than {TOLERANCES[name]:.0e}")
            largest[name] = max(largest[name], value)
        best_score = max(best_score, float(expected[1][0, :, 4].max()))

    if best_score < CONFIDENT:
        raise ValueError(f"no case has a detection of score {CONFIDENT}, so nothing checked the confident tolerances")

    return largest


def case_pixels(image):
    """Return the model input of a red disc on light blue for DRAWN_BALL, and of seeded noise for a number."""
    if image == DRAWN_BALL:
        rows, columns = np.ogrid[:IMAGE_SIZE, :IMAGE_SIZE]
        disc = (rows - IMAGE_SIZE / 2) ** 2 + (columns - IMAGE_SIZE / 2) ** 2 < 220**2
        image = np.where(disc, np.uint8([210, 30, 30])[:, None, None], np.uint8([135, 180, 220])[:, None, None])
    else:
        image = np.random.RandomState(image).randint(0, 256, (3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)

    return (image.astype(np.float32) / np.float32(127.5) - 1)[None]


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
