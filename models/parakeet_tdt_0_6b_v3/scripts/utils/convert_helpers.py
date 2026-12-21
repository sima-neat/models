"""Compare the exported graphs with the upstream model, and compute log-mel features from the frontend arrays."""

from __future__ import annotations

import math
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from surgery import (
    ENCODER_WEIGHTS_FILE,
    FRONTEND_FILE,
    HOP_LENGTH,
    INPUTS,
    JOINER_INPUTS,
    MEL_BINS,
    OUTPUT,
    PREDICTOR_INPUTS,
    PROCESSOR_FILE,
    SAMPLE_RATE,
    SUBSAMPLING_STRIDES,
    TOKENIZER_FILE,
    Window,
    decoder_shapes,
    padding_inputs,
)


def compare_encoder(
    graph: Path, model: Any, window: Window, seeds: range, *, atol: float, rtol: float, threads: int
) -> float:
    """Compare the exported encoder with the upstream model on one seeded window per seed and return max difference."""
    import torch

    encoder = session(graph, threads)
    largest = 0.0
    for seed, valid in zip(seeds, parity_windows(window), strict=True):
        features = np.random.default_rng(seed).normal(size=(1, window.mel_frames, MEL_BINS)).astype(np.float32)
        features[:, valid:] = 0
        masks, bias = padding_inputs(window, valid)
        rows = math.ceil(valid / SUBSAMPLING_STRIDES[-1])

        with torch.inference_mode():
            attention_mask = (torch.arange(window.mel_frames)[None] < valid).long()
            expected = model.get_audio_features(torch.from_numpy(features), attention_mask=attention_mask)
        expected = expected.pooler_output.numpy()[:, :rows]
        (actual,) = encoder.run([OUTPUT], dict(zip(INPUTS, (features[:, None], masks, bias), strict=True)))

        # Upstream leaves padded rows undefined, and the decoder reads only the rows that hold audio.
        np.testing.assert_allclose(actual[:, :rows], expected, atol=atol, rtol=rtol)
        largest = max(largest, float(np.max(np.abs(actual[:, :rows] - expected))))

    return largest


def parity_windows(window: Window) -> list[int]:
    """Valid log-mel frames of each seeded window: a full one, a recording's first one, and one that ends
    between two encoder rows."""
    first = (window.chunk_seconds + window.right_seconds) * SAMPLE_RATE // HOP_LENGTH
    return [window.mel_frames, first, first - SUBSAMPLING_STRIDES[-1] // 2 - 1]


def compare_decoder(graphs: dict[str, Path], model: Any, seed: int, *, atol: float, rtol: float, threads: int) -> None:
    """Compare one decoder step of the exported predictor and joiner with the upstream model on seeded inputs."""
    import torch

    rng = np.random.default_rng(seed)
    shapes = decoder_shapes(model)
    token = rng.integers(0, model.config.vocab_size, size=(1, 1))
    state = np.zeros(shapes["predictor"]["hidden"], np.float32)
    frame = rng.normal(size=shapes["joiner"]["encoder_frame"]).astype(np.float32)

    with torch.inference_mode():
        # Without a cache the upstream predictor starts from the zero state.
        prediction = model.decoder(torch.from_numpy(token))
        logits = model.joint(prediction, torch.from_numpy(frame)).numpy()

    predictor_inputs = dict(zip(PREDICTOR_INPUTS, (token, state, state), strict=True))
    (predicted,) = session(graphs["predictor"], threads).run(["prediction"], predictor_inputs)
    np.testing.assert_allclose(predicted, prediction.numpy(), atol=atol, rtol=rtol)

    joiner_inputs = dict(zip(JOINER_INPUTS, (frame, predicted), strict=True))
    heads = session(graphs["joiner"], threads).run(None, joiner_inputs)
    np.testing.assert_allclose(np.concatenate(heads, axis=-1), logits, atol=atol, rtol=rtol)


def session(path: Path, threads: int) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    # The check measures each graph as written, without ONNX Runtime's own rewrites.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def log_mel(audio: np.ndarray, frontend: dict[str, Any], extractor: Any) -> np.ndarray:
    """The extractor's normalized log-mel features of one recording, from the frontend arrays alone."""
    filters, window = frontend["mel_filters"].numpy(), frontend["window"].numpy()
    emphasized = np.concatenate((audio[:1], audio[1:] - np.float32(extractor.preemphasis) * audio[:-1]))
    padded = np.pad(emphasized, extractor.n_fft // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, extractor.n_fft)[:: extractor.hop_length]
    spectrum = np.fft.rfft(frames * np.pad(window, (extractor.n_fft - extractor.win_length) // 2), axis=-1)
    features = np.log((np.abs(spectrum) ** 2) @ filters.T + 2.0**-24)[: len(audio) // extractor.hop_length]

    return (features - features.mean(axis=0)) / (features.std(axis=0, ddof=1) + 1e-5)


def feature_extractor(checkpoint_dir: Path) -> Any:
    """The upstream feature extractor of the checkpoint, loaded offline."""
    from transformers import ParakeetFeatureExtractor

    return ParakeetFeatureExtractor.from_pretrained(checkpoint_dir, local_files_only=True)


def frontend_arrays(extractor: Any) -> dict[str, Any]:
    """The mel filters and the analysis window the upstream feature extractor applies, as float32 tensors."""
    import torch

    return {
        "mel_filters": extractor.mel_filters.to(torch.float32).contiguous(),
        # The extractor builds this window inside each call and keeps no copy of it.
        "window": torch.hann_window(extractor.win_length, periodic=False, dtype=torch.float32),
    }


def write_application_files(checkpoint_dir: Path, converted_dir: Path) -> None:
    """Write upstream's tokenizer and processor configuration as they are, and the log-mel frontend arrays."""
    for name in (TOKENIZER_FILE, PROCESSOR_FILE):
        shutil.copyfile(checkpoint_dir / name, converted_dir / name)

    frontend = frontend_arrays(feature_extractor(checkpoint_dir))
    np.savez(converted_dir / FRONTEND_FILE, **{name: array.numpy() for name, array in frontend.items()})


def publish_outputs(converted_dir: Path, output_dir: Path, declared_outputs: Sequence[str]) -> None:
    """Move every declared conversion output, and the encoder's external weights, into a new output_dir."""
    names = [*declared_outputs, ENCODER_WEIGHTS_FILE]
    missing = [name for name in names if not (converted_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"the conversion did not write {', '.join(missing)} in {converted_dir}")

    output_dir.mkdir()
    for name in names:
        (converted_dir / name).rename(output_dir / name)
