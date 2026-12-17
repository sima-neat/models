"""Rewrite BlueV3's ONNX graphs and verify the host-guided step and PCM output against the original graphs."""

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from model_registry.conversion import conversion_outputs
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model
from runtime_inputs import ROPE_TABLE_KEY, build_time_table, pack_rope_input, validation_inputs
from surgery import DENOISING_STEPS, LATENT_LENGTH, PCM_PER_FRAME, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]
# Include the shortest and longest masks, and sentences with more text tokens than latent frames.
CHECK_LENGTHS = ((1, 1), (24, 18), (53, 59), (160, 128), (12, 192), (147, 192), (192, 192))
CHECK_STEPS = (0, 3, 7)
SEED = 42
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


def validate_source(source):
    paths = tuple(item["path"] for item in source["files"])
    if source["type"] != "file_set" or source["entrypoint"] != SOURCE_FILES[0] or paths != SOURCE_FILES:
        raise ValueError(f"expected BlueV3 file set {SOURCE_FILES} with the vector estimator first, got {paths}")


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def padded(value):
    return np.pad(value, ((0, 0), (0, 0), (0, LATENT_LENGTH - value.shape[-1])))[:, :, None, :]


def check_output(reference, actual, label):
    # The largest absolute difference measured with the pinned voice and text encoder was 4.8e-6.
    if actual.shape != reference.shape or not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError(f"{label}: expected finite outputs of shape {reference.shape}, got {actual.shape}")
    np.testing.assert_allclose(actual, reference, rtol=0, atol=3e-5, equal_nan=False, err_msg=label)
    delta = np.abs(reference - actual)
    relative = np.linalg.norm(delta) / np.linalg.norm(reference)
    if not np.isfinite(relative) or relative > 1e-5:
        raise ValueError(f"{label}: expected relative L2 at most 1e-5, measured {relative}")
    return float(delta.max())


def check_step(source, derived, data, text, style, latent, times, step):
    frames = latent.shape[2]
    latent_mask = np.ones((1, 1, frames), np.float32)
    text_mask = np.ones((1, 1, text.shape[2]), np.float32)
    reference = source.run(None, {
        "noisy_latent": latent, "text_emb": text, "style_ttl": style, "latent_mask": latent_mask,
        "text_mask": text_mask, "current_step": np.array([step], np.float32),
        "total_step": np.array([DENOISING_STEPS], np.float32), "cfg_scale": np.array([4.0], np.float32),
    })[0]
    feeds = {
        "noisy_latent": padded(latent),
        "latent_mask": padded(latent_mask),
        "text_mask": padded(text_mask).transpose(0, 3, 2, 1),
        "time_sinusoidal": times[step],
        "rope_tables": pack_rope_input(data[ROPE_TABLE_KEY], padded(latent_mask), padded(text_mask)),
    }
    unconditional_text = np.broadcast_to(data["unconditional_text"][:, :, None, :], (1, 256, 1, LATENT_LENGTH))
    branches = (
        (padded(text), style, data["conditional_style_key"]),
        (unconditional_text, data["unconditional_style_value"], data["unconditional_style_key"]),
    )
    velocities = []
    for embedding, value, key in branches:
        feeds.update(text_emb=embedding, style_ttl=value.transpose(0, 2, 1)[:, :, None, :],
                     style_key=key.transpose(0, 2, 1)[:, :, None, :])
        velocities.append(derived.run(None, feeds)[0][:, :, 0, :frames])
    conditional, unconditional = velocities
    updated = latent + (4 * conditional - 3 * unconditional) / DENOISING_STEPS
    return check_output(reference, updated, f"step {step}, {frames} frames and {text.shape[2]} tokens")


def check_vector(source, derived, tables, encoder, voice, vocab):
    reference, candidate = session(source), session(derived)
    with np.load(tables) as archive:
        data = dict(archive)
    times = build_time_table(DENOISING_STEPS, data["time_frequencies"])
    rng = np.random.default_rng(SEED)
    errors = []
    for frames, tokens in CHECK_LENGTHS:
        # The model is sensitive to arbitrary Gaussian style and text. Generate these with the released encoder.
        text, style = validation_inputs(encoder, voice, vocab, tokens)
        latent = rng.standard_normal((1, 144, frames), dtype=np.float32)
        for step in CHECK_STEPS:
            errors.append(check_step(reference, candidate, data, text, style, latent, times, step))
    return max(errors)


def check_vocoder(source, derived):
    reference, candidate = session(source), session(derived)
    rng = np.random.default_rng(SEED)
    errors = []
    for length in (1, 160, LATENT_LENGTH):
        latent = rng.standard_normal((1, 144, length), dtype=np.float32)
        waveform = reference.run(None, {"latent": latent})[0]
        frames = candidate.run(None, {"latent": padded(latent)})[0]
        # Compare the natural-length input with only the valid prefix of the flat HWC output.
        pcm = frames.transpose(0, 2, 3, 1).reshape(1, -1)[:, :length * 6 * PCM_PER_FRAME]
        errors.append(check_output(waveform, pcm, f"vocoder at length {length}"))
    return max(errors)


def convert(source, output_dir):
    root = source.parents[1]
    estimator, vocoder, duration, encoder, voice, vocab, *_, scorer, tokens = (root / path for path in SOURCE_FILES)
    with tempfile.TemporaryDirectory(prefix="blue_v3-") as work:
        velocity, decoder, tables = prepare_model((estimator, vocoder), Path(work) / "surgery")
        vector_error = check_vector(estimator, velocity, tables, encoder, voice, vocab)
        vocoder_error = check_vocoder(vocoder, decoder)

        english = Path(work) / "english.npz"
        dictionary = root / "frontend/polyg2p_data"
        np.savez(english, **{name: np.frombuffer((dictionary / name).read_bytes(), np.uint8) for name in ENGLISH_FILES})
        files = [velocity, decoder, tables, duration, encoder, voice, vocab, english, scorer, tokens]
        destinations = [output_dir / name for name in conversion_outputs(MODEL_DIR)]
        output_dir.mkdir(parents=True, exist_ok=False)
        for path, target in zip(files, destinations, strict=True):
            shutil.copyfile(path, target)
    print(f"BlueV3 ONNX Runtime checks passed with max abs errors of {vector_error:.2e} for guided steps "
          f"and {vocoder_error:.2e} for PCM: {destinations[0]}")
    return destinations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion", default="default", help="conversion in model.yaml")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    conversions = load_and_validate_model(MODEL_DIR)["conversion"]
    if args.conversion not in conversions:
        parser.error(f"unknown conversion {args.conversion!r}, expected one of {list(conversions)}")
    source = conversions[args.conversion]["source"]
    validate_source(source)
    entrypoint, *_ = Fetcher().fetch_source(source)
    convert(entrypoint, args.output_dir.resolve())


if __name__ == "__main__":
    main()
