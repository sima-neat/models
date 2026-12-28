"""Prepare the two fixed-profile Supertonic 3 ONNX components for Modalix.

convert.py calls prepare_model on Supertone's official graphs, then compares the derived graphs with them. The
rewrites of the vector estimator are in vector_transforms.py and those of the vocoder in vocoder_surgery.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from runtime_inputs import MAX_SEQUENCE_LENGTH
from vector_transforms import (
    externalize,
    extract,
    lift,
    optimize,
    sha256,
    staticize,
)
from vocoder_surgery import (
    LATENT_LENGTH,
    VOCODER_SOURCE_SHA256,
)
from vocoder_surgery import (
    optimize as optimize_vocoder,
)
from vocoder_surgery import (
    staticize_and_simplify as staticize_vocoder,
)

SURGERY_SEED = 1101
# The application's Euler schedule. Surgery checks the host time table and the derived graph at each of its steps.
DENOISING_STEPS = 8
VECTOR_GRAPH_SHA256 = "79f6c51e73f4c8c20450fcede73fccbc183f4b22e5e20b78d64bc3aa585def5a"
VOCODER_GRAPH_SHA256 = "d8c28b47a83c2d4b9ec09c02c5ea6971e95291b8dafdd600e6855d6c6e471149"


def prepare_model(source: tuple[Path, Path], output_dir: Path) -> tuple[Path, Path, Path]:
    """Rewrite Supertone's vector estimator and vocoder for the compiled length of 192 frames and characters.

    source is Supertone's vector_estimator.onnx and vocoder.onnx, in that order. Returns the derived vector
    estimator, the derived vocoder, and the runtime data: the tables the application reads at run time.
    """

    vector_source, vocoder_source = source
    output_dir.mkdir(parents=True, exist_ok=False)
    vector_graph, runtime_data = _prepare_vector(vector_source, output_dir)
    vocoder_graph = _prepare_vocoder(vocoder_source, output_dir)

    return vector_graph, vocoder_graph, runtime_data


def _prepare_vector(source: Path, output_dir: Path) -> tuple[Path, Path]:
    intermediate = output_dir / "intermediate"
    intermediate.mkdir(parents=True, exist_ok=True)
    reference = intermediate / "deterministic_reference.npz"
    _vector_reference(reference)

    static = intermediate / "vector_estimator.static.onnx"
    rank3 = intermediate / "vector_field.rank3.onnx"
    all4d = intermediate / "vector_field.all4d.onnx"
    optimized = intermediate / "vector_field.all4d.opt.onnx"
    final = output_dir / "supertonic_vector_estimator.onnx"
    runtime_data = output_dir / "supertonic_runtime_data.npz"

    staticize(source, static)
    extract(static, rank3)
    lift(rank3, all4d)
    optimize(all4d, optimized)
    externalize(optimized, final, runtime_data, source, [reference], DENOISING_STEPS)
    graph_hash = sha256(final)
    if graph_hash != VECTOR_GRAPH_SHA256:
        raise RuntimeError(f"vector graph hash {graph_hash} != {VECTOR_GRAPH_SHA256}")

    return final, runtime_data


def _vector_reference(path: Path) -> None:
    """Create deterministic inputs used only for surgery equivalence checks."""

    rng = np.random.default_rng(SURGERY_SEED)
    latent_mask = np.zeros((1, 1, LATENT_LENGTH), dtype=np.float32)
    latent_mask[..., :160] = 1.0
    text_mask = np.zeros((1, 1, MAX_SEQUENCE_LENGTH), dtype=np.float32)
    text_mask[..., :128] = 1.0
    np.savez(
        path,
        noisy_latent_padded=rng.standard_normal((1, 144, LATENT_LENGTH), dtype=np.float32),
        text_emb_padded=rng.standard_normal((1, 256, MAX_SEQUENCE_LENGTH), dtype=np.float32),
        style_ttl=rng.standard_normal((1, 50, 256), dtype=np.float32),
        latent_mask_padded=latent_mask,
        text_mask_padded=text_mask,
    )


def _prepare_vocoder(source: Path, output_dir: Path) -> Path:
    actual_hash = sha256(source)
    if actual_hash != VOCODER_SOURCE_SHA256:
        raise ValueError(f"unexpected vocoder source hash: {actual_hash}")

    final = output_dir / "supertonic_vocoder.onnx"
    model = staticize_vocoder(source)
    optimize_vocoder(model, final)
    graph_hash = sha256(final)
    if graph_hash != VOCODER_GRAPH_SHA256:
        raise RuntimeError(f"vocoder graph hash {graph_hash} != {VOCODER_GRAPH_SHA256}")

    return final
