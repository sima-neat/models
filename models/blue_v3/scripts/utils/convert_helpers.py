"""Run BlueV3's original graphs and the derived ones on the same inputs, and compare their outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from model_utils.onnx_graph import open_session
from runtime_inputs import ROPE_TABLE_KEY, build_time_table, check_token_ids, load_voice, pack_rope_input
from surgery import DENOISING_STEPS, LATENT_LENGTH, PCM_PER_FRAME


def compare_estimator(
    source: Path,
    derived: Path,
    runtime_data: Path,
    conditioning: tuple[Path, Path, Path],
    *,
    lengths: tuple[tuple[int, int], ...],
    steps: tuple[int, ...],
    seed: int,
    tolerance: dict[str, float],
) -> float:
    """Compare a guided step of the original graph at its natural length with two derived calls and the host update.

    The model is sensitive to arbitrary Gaussian text and style. `conditioning` names the original text encoder,
    voice and vocabulary, which supply both.
    """
    encoder_path, voice, vocab = conditioning
    encoder, reference, candidate = open_session(encoder_path), open_session(source), open_session(derived)
    style, _ = load_voice(voice)
    with np.load(runtime_data) as archive:
        data = dict(archive)
    times = build_time_table(DENOISING_STEPS, data["time_frequencies"])
    unconditional_text = np.broadcast_to(data["unconditional_text"][:, :, None, :], (1, 256, 1, LATENT_LENGTH))

    rng = np.random.default_rng(seed)
    errors = []
    for frames, tokens in lengths:
        feeds = {**text_feeds(vocab, tokens), "style_ttl": style}
        (text,) = encoder.run(None, feeds)
        latent = rng.standard_normal((1, 144, frames), dtype=np.float32)
        latent_mask, text_mask = np.ones((1, 1, frames), np.float32), feeds["text_mask"]
        shared = {
            "noisy_latent": padded(latent),
            "latent_mask": padded(latent_mask),
            "text_mask": padded(text_mask).transpose(0, 3, 2, 1),
            "rope_tables": pack_rope_input(data[ROPE_TABLE_KEY], padded(latent_mask), padded(text_mask)),
        }
        branches = (
            (padded(text), style, data["conditional_style_key"]),
            (unconditional_text, data["unconditional_style_value"], data["unconditional_style_key"]),
        )

        for step in steps:
            original_inputs = {
                "noisy_latent": latent,
                "text_emb": text,
                "style_ttl": style,
                "latent_mask": latent_mask,
                "text_mask": text_mask,
                "current_step": np.array([step], np.float32),
                "total_step": np.array([DENOISING_STEPS], np.float32),
                "cfg_scale": np.array([4.0], np.float32),
            }
            (expected,) = reference.run(None, original_inputs)
            conditional, unconditional = (
                candidate.run(
                    None,
                    {
                        **shared,
                        "time_sinusoidal": times[step],
                        "text_emb": text_emb,
                        "style_ttl": style_nchw(style_value),
                        "style_key": style_nchw(style_key),
                    },
                )[0][:, :, 0, :frames]
                for text_emb, style_value, style_key in branches
            )
            actual = latent + (4 * conditional - 3 * unconditional) / DENOISING_STEPS
            label = f"step {step}, {frames} frames and {tokens} tokens"
            errors.append(check_output(expected, actual, label, tolerance))

    return max(errors)


def compare_vocoder(
    source: Path, derived: Path, *, lengths: tuple[int, ...], seed: int, tolerance: dict[str, float]
) -> float:
    """Compare the original waveform at its natural length with the valid prefix of the derived PCM frames."""
    reference, candidate = open_session(source), open_session(derived)
    rng = np.random.default_rng(seed)
    errors = []
    for length in lengths:
        latent = rng.standard_normal((1, 144, length), dtype=np.float32)
        (expected,) = reference.run(None, {"latent": latent})
        (frames,) = candidate.run(None, {"latent": padded(latent)})
        actual = frames.transpose(0, 2, 3, 1).reshape(1, -1)[:, : length * 6 * PCM_PER_FRAME]
        errors.append(check_output(expected, actual, f"vocoder at length {length}", tolerance))

    return max(errors)


def compare_text_model(
    source: Path,
    derived: Path,
    style_input: str,
    voice: Path,
    vocab: Path,
    *,
    lengths: tuple[int, ...],
    tolerance: dict[str, float],
) -> float:
    """Compare a text model that stays on the CPU with its original at several natural lengths."""
    reference, candidate = open_session(source), open_session(derived)
    style = dict(zip(("style_ttl", "style_dp"), load_voice(voice), strict=True))[style_input]
    errors = []
    for tokens in lengths:
        feeds = {**text_feeds(vocab, tokens), style_input: style}
        (expected,), (actual,) = reference.run(None, feeds), candidate.run(None, feeds)
        errors.append(check_output(expected, actual, f"{source.stem} at {tokens} tokens", tolerance))

    return max(errors)


def text_feeds(vocab: Path, tokens: int) -> dict[str, np.ndarray]:
    return {"text_ids": check_token_ids(vocab, tokens), "text_mask": np.ones((1, 1, tokens), np.float32)}


def padded(value: np.ndarray) -> np.ndarray:
    """A [1, C, length] array zero-padded to [1, C, 1, LATENT_LENGTH]."""
    return np.pad(value, ((0, 0), (0, 0), (0, LATENT_LENGTH - value.shape[-1])))[:, :, None, :]


def style_nchw(value: np.ndarray) -> np.ndarray:
    return value.transpose(0, 2, 1)[:, :, None, :]


def check_output(reference: np.ndarray, actual: np.ndarray, label: str, tolerance: dict[str, float]) -> float:
    """Return the largest absolute error of a finite output within tolerance, or raise."""
    if actual.shape != reference.shape or not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError(f"{label}: expected finite outputs of shape {reference.shape}, got {actual.shape}")

    delta = np.abs(reference - actual)
    largest = float(delta.max())
    relative = float(np.linalg.norm(delta) / np.linalg.norm(reference))
    # A zero reference makes the relative error NaN, which must not pass.
    if largest > tolerance["max_absolute_error"] or not relative <= tolerance["relative_l2"]:
        raise ValueError(f"{label}: max abs {largest:.2e} and relative L2 {relative:.2e}, allowed {tolerance}")

    return largest
