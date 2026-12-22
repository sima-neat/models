"""Run Supertone's official graphs and the derived ones on the same seeded inputs, and compare their outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from graph_tools import compare
from runtime_inputs import MAX_SEQUENCE_LENGTH, ROPE_TABLE_KEY, build_time_table, pack_rope_input
from vector_transforms import ort_session, source_constants, style_nchw
from vocoder_surgery import LATENT_CHANNELS, LATENT_LENGTH


def compare_estimator(
    source: Path,
    derived: Path,
    runtime_data: Path,
    *,
    lengths: tuple[tuple[int, int], ...],
    steps: tuple[int, ...],
    total_steps: int,
    seed: int,
    tolerance: dict[str, float],
) -> dict[str, float]:
    """Compare a full guided step of Supertone's graph at its natural length with two derived-graph calls.

    The source graph takes unpadded inputs and returns the guided update. The derived graph runs at the
    compiled length, once with the text and voice and once with the unconditional runtime data, and the
    host applies x + (4 c - 3 u) / total_steps. This covers every surgery stage, including the guidance split
    and the mask-aware edge fill at padded positions. Returns the worst error over the (latent, text) lengths
    and steps.
    """
    reference = ort_session(source)
    candidate = ort_session(derived)
    constants = source_constants(source)
    with np.load(runtime_data) as archive:
        rope = archive[ROPE_TABLE_KEY]

    times = build_time_table(total_steps)
    rng = np.random.default_rng(seed)
    style = rng.standard_normal((1, 50, 256), dtype=np.float32)
    comparisons = []
    for latent_length, text_length in lengths:
        latent = rng.standard_normal((1, 144, latent_length), dtype=np.float32)
        text = rng.standard_normal((1, 256, text_length), dtype=np.float32)
        latent_mask = padded(np.ones((1, 1, latent_length), np.float32))
        text_mask = padded(np.ones((1, 1, text_length), np.float32)).transpose(0, 3, 2, 1)
        unconditional_text = np.broadcast_to(constants["unconditional_text"], (1, 256, MAX_SEQUENCE_LENGTH))
        branches = (
            (padded(text), style, constants["conditional_style_key"]),
            (
                np.ascontiguousarray(unconditional_text[:, :, None, :], dtype=np.float32),
                constants["unconditional_style_value"],
                constants["unconditional_style_key"],
            ),
        )

        for step in steps:
            expected = reference.run(
                None,
                {
                    "noisy_latent": latent,
                    "text_emb": text,
                    "style_ttl": style,
                    "latent_mask": np.ones((1, 1, latent_length), np.float32),
                    "text_mask": np.ones((1, 1, text_length), np.float32),
                    "current_step": np.asarray([step], np.float32),
                    "total_step": np.asarray([total_steps], np.float32),
                },
            )[0]
            conditional, unconditional = (
                candidate.run(
                    None,
                    {
                        "noisy_latent": padded(latent),
                        "text_emb": text_emb,
                        "style_ttl": style_nchw(style_value),
                        "style_key": style_nchw(style_key),
                        "latent_mask": latent_mask,
                        "text_mask": text_mask,
                        "time_sinusoidal": times[step],
                        "rope_tables": pack_rope_input(rope, latent_mask, text_mask),
                    },
                )[0][:, :, 0, :latent_length]
                for text_emb, style_value, style_key in branches
            )
            actual = latent + (4.0 * conditional - 3.0 * unconditional) / total_steps
            comparisons.append(compare(expected, actual))

    return worst_error("vector estimator", comparisons, tolerance)


def padded(value: np.ndarray) -> np.ndarray:
    """A [1, C, length] array zero-padded to [1, C, 1, MAX_SEQUENCE_LENGTH]."""
    result = np.zeros((1, value.shape[1], 1, MAX_SEQUENCE_LENGTH), dtype=np.float32)
    result[..., : value.shape[2]] = value[:, :, None, :]

    return result


def compare_vocoder(
    source: Path, derived: Path, *, length: int, seed: int, tolerance: dict[str, float]
) -> dict[str, float]:
    """Compare Supertone's waveform with the derived vocoder's output frames, read in order as one waveform.

    Both take one seeded latent of the natural `length`, zero-padded to the compiled length.
    """
    latent = np.zeros((1, LATENT_CHANNELS, LATENT_LENGTH), np.float32)
    latent[..., :length] = np.random.default_rng(seed).standard_normal((1, LATENT_CHANNELS, length), dtype=np.float32)

    expected = ort_session(source).run(None, {"latent": latent})[0]
    frames = ort_session(derived).run(None, {"latent": latent[:, :, None, :]})[0]
    actual = frames.transpose(0, 2, 3, 1).reshape(1, -1)

    return worst_error("vocoder", [compare(expected, actual)], tolerance)


def worst_error(name: str, comparisons: list[dict[str, Any]], tolerance: dict[str, float]) -> dict[str, float]:
    """The worst error of graph_tools.compare's results, which must be finite and within tolerance."""
    if not all(item["shape_equal"] and item["finite"] for item in comparisons):
        raise ValueError(f"derived {name} output has the wrong shape or a non-finite value")

    worst = {
        "max_absolute_error": max(item["max_absolute_error"] for item in comparisons),
        "relative_l2": max(item["relative_l2"] for item in comparisons),
        "min_cosine_similarity": min(item["cosine_similarity"] for item in comparisons),
    }
    if (
        worst["max_absolute_error"] > tolerance["max_absolute_error"]
        or worst["relative_l2"] > tolerance["relative_l2"]
        or worst["min_cosine_similarity"] < tolerance["min_cosine_similarity"]
    ):
        raise ValueError(f"derived {name} departs from the source: {worst}, allowed {tolerance}")

    return worst
