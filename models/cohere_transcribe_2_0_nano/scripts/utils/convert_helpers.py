"""Support convert.py with Cohere frontend and cached decoder checks against the upstream model."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from surgery import (
    COMPONENT_ID,
    DECODER_INPUTS,
    INPUTS,
    MASKED_ATTENTION_BIAS,
    OUTPUT,
    SUBSAMPLING_STRIDES,
    Clip,
    Decoder,
    cross_attention_inputs,
    padding_inputs,
)


def frontend_arrays(extractor):
    """The mel filters and the analysis window the upstream feature extractor applies, as float32 tensors."""
    import torch

    return {
        "mel_filters": extractor.mel_filters.to(torch.float32).contiguous(),
        # The extractor builds this window inside each call and keeps no copy of it.
        "window": torch.hann_window(extractor.win_length, periodic=False, dtype=torch.float32),
    }


def log_mel(audio, frontend, extractor):
    """The extractor's normalized log-mel features of one recording, from the saved arrays alone, without its
    dither."""
    filters, window = frontend["mel_filters"].numpy(), frontend["window"].numpy()
    emphasized = np.concatenate((audio[:1], audio[1:] - np.float32(extractor.preemphasis) * audio[:-1]))
    padded = np.pad(emphasized, extractor.n_fft // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, extractor.n_fft)[:: extractor.hop_length]
    spectrum = np.fft.rfft(frames * np.pad(window, (extractor.n_fft - extractor.win_length) // 2), axis=-1)
    features = np.log((np.abs(spectrum) ** 2) @ filters.T + 2.0**-24)[: len(audio) // extractor.hop_length]
    return (features - features.mean(axis=0)) / (features.std(axis=0, ddof=1) + 1e-5)


def _session(path: Path) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    # The check measures each graph as written, without ONNX Runtime's own rewrites.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def compare_with_reference(
    paths: dict[str, Path], reference: dict[str, Any], clip: Clip, steps: Decoder, *, atol: float, rtol: float
) -> tuple[float, float]:
    """Return the largest errors on unpadded encoder rows and on each step of the reference sequence."""
    encoder = _session(paths[COMPONENT_ID])
    largest_state = 0.0
    states = []
    for features, valid in zip(reference["features"].numpy(), reference["valid_frames"], strict=True):
        masks, bias = padding_inputs(clip, valid)
        (actual,) = encoder.run([OUTPUT], dict(zip(INPUTS, (features[None, None], masks, bias), strict=True)))
        states.append(actual)
    del encoder

    for actual, expected, valid in zip(
        states, reference["cross_states"].numpy(), reference["valid_frames"], strict=True
    ):
        # Upstream's padded rows hold values the decoder never reads, because the cross-attention bias masks them.
        rows = math.ceil(valid / SUBSAMPLING_STRIDES[-1])
        np.testing.assert_allclose(actual[0, :rows], expected[:rows], atol=atol, rtol=rtol, equal_nan=False)
        largest_state = max(largest_state, float(np.max(np.abs(actual[0, :rows] - expected[:rows]))))

    clip_index = int(reference["decoder_clip"])
    valid_rows = math.ceil(reference["valid_frames"][clip_index] / SUBSAMPLING_STRIDES[-1])
    cross_bias = np.zeros([1, 1, clip.encoded_frames], np.float32)
    cross_bias[..., valid_rows:] = MASKED_ATTENTION_BIAS
    cross_keys, cross_values = cross_attention_inputs(states[clip_index], steps)
    keys, values = np.zeros(steps.key_cache_shape, np.float32), np.zeros(steps.value_cache_shape, np.float32)
    self_bias = np.full([1, 1, steps.max_tokens], MASKED_ATTENTION_BIAS, np.float32)
    decoder = _session(paths["decoder"])
    largest_logit = 0.0
    for position, (token, expected) in enumerate(
        zip(reference["tokens"].tolist(), reference["logits"].numpy(), strict=True)
    ):
        feeds = (
            np.array([[token]]),
            np.array([position]),
            keys,
            values,
            self_bias,
            cross_keys,
            cross_values,
            cross_bias,
        )
        logits, next_keys, next_values = decoder.run(None, dict(zip(DECODER_INPUTS, feeds, strict=True)))
        keys[..., position], values[:, :, position] = next_keys[..., 0], next_values[:, :, 0]
        self_bias[..., position] = 0
        np.testing.assert_allclose(logits[0], expected, atol=atol, rtol=rtol, equal_nan=False)
        largest_logit = max(largest_logit, float(np.max(np.abs(logits[0] - expected))))
    return largest_state, largest_logit
