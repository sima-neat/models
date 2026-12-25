"""Rewrite BlueV3's ONNX graphs with surgery.py and check each one against the original in ONNX Runtime.

See docs/getting-started.md for setup and commands.
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
from model_registry.model import conversion_outputs
from model_utils.convert import fetch_source, parse_arguments
from surgery import prepare_model
from utils.convert_helpers import compare_estimator, compare_text_model, compare_vocoder

MODEL_DIR = Path(__file__).resolve().parents[1]

ENGLISH_FILES = ("en.lex", "en.g2p", "en-large.g2p")
SOURCE_FILES = (
    "onnx_plain/vector_estimator.onnx",
    "onnx_plain/vocoder.onnx",
    "onnx_plain/duration_predictor_style.onnx",
    "onnx_plain/text_encoder.onnx",
    "voices/noa.json",
    "onnx_plain/vocab.json",
    *(f"frontend/polyg2p_data/{name}" for name in ENGLISH_FILES),
    "scorer.onnx",
    "scorer_vocab.json",
)

SEED = 42
# (latent, text) lengths: the shortest and longest masks, and more text tokens than latent frames.
ESTIMATOR_LENGTHS = ((1, 1), (24, 18), (53, 59), (160, 128), (12, 192), (147, 192), (192, 192))
ESTIMATOR_STEPS = (0, 3, 7)
VOCODER_LENGTHS = (1, 160, 192)
TEXT_LENGTHS = (1, 18, 59, 128, 192)
# The largest absolute difference measured with the pinned voice and text encoder was 4.8e-6.
TOLERANCE = {"max_absolute_error": 3e-5, "relative_l2": 1e-5}


def validate_source(source):
    paths = tuple(item["path"] for item in source["files"])
    if source["type"] != "file_set" or source["entrypoint"] != SOURCE_FILES[0] or paths != SOURCE_FILES:
        raise ValueError(f"expected BlueV3 file set {SOURCE_FILES} with the vector estimator first, got {paths}")


def convert(source, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    # source is the entrypoint, one folder below the root of its file set.
    root = source.parents[1]
    estimator, vocoder, duration, encoder, voice, vocab, *_, scorer, scorer_vocab = (
        root / path for path in SOURCE_FILES
    )
    output_files = [output_dir / name for name in conversion_outputs(MODEL_DIR)]

    with tempfile.TemporaryDirectory(prefix="blue_v3-") as temporary:
        derived_files = prepare_model((estimator, vocoder, duration, encoder), Path(temporary) / "surgery")
        errors = compare_outputs((estimator, vocoder, duration, encoder), derived_files, voice, vocab)
        english = pack_dictionaries(root / "frontend/polyg2p_data", Path(temporary) / "english.npz")

        output_dir.mkdir(parents=True)
        files = [*derived_files, voice, vocab, english, scorer, scorer_vocab]
        for path, output_file in zip(files, output_files, strict=True):
            shutil.copyfile(path, output_file)

    differences = ", ".join(f"{name} {error:.1e}" for name, error in errors.items())
    print(f"ONNX Runtime check against the original graphs passed (max abs: {differences}): {output_files[0]}")


def compare_outputs(official_files, derived_files, voice, vocab):
    """Return each graph's largest absolute error. Raise when one departs from its original by more than TOLERANCE."""
    estimator, vocoder, duration, encoder = official_files
    derived_estimator, derived_vocoder, runtime_data, derived_duration, derived_encoder = derived_files

    return {
        "vector estimator": compare_estimator(
            estimator,
            derived_estimator,
            runtime_data,
            (encoder, voice, vocab),
            lengths=ESTIMATOR_LENGTHS,
            steps=ESTIMATOR_STEPS,
            seed=SEED,
            tolerance=TOLERANCE,
        ),
        "vocoder": compare_vocoder(vocoder, derived_vocoder, lengths=VOCODER_LENGTHS, seed=SEED, tolerance=TOLERANCE),
        "duration predictor": compare_text_model(
            duration, derived_duration, "style_dp", voice, vocab, lengths=TEXT_LENGTHS, tolerance=TOLERANCE
        ),
        "text encoder": compare_text_model(
            encoder, derived_encoder, "style_ttl", voice, vocab, lengths=TEXT_LENGTHS, tolerance=TOLERANCE
        ),
    }


def pack_dictionaries(directory, output_file):
    """Store the English front end's dictionaries as one conversion output."""
    contents = {name: np.frombuffer((directory / name).read_bytes(), np.uint8) for name in ENGLISH_FILES}
    np.savez(output_file, **contents)
    return output_file


def main():
    source, output_dir = parse_arguments(__doc__, MODEL_DIR)
    validate_source(source)
    convert(fetch_source(source), output_dir)


if __name__ == "__main__":
    main()
