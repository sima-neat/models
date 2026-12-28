"""Compare upstream's streaming encoder with the exported encoder graph, extract frontend arrays and publish outputs."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from surgery import (
    ATTENTION_BIAS,
    ENCODED,
    ENCODER_WEIGHTS_FILE,
    FEATURE_STATE,
    FEATURES,
    FRONTEND_FILE,
    LANGUAGE,
    MASKED_SCORE,
    PROCESSOR_CONFIG_FILE,
    SUBSAMPLING_KERNEL,
    SUBSAMPLING_MASK,
    TOKENIZER_FILE,
    ChunkSizes,
)


def parity_features(sizes: ChunkSizes, chunks: int, seed: int) -> list[np.ndarray]:
    """Seeded random log-mel features for consecutive calls: the shorter first chunk, then full chunks."""
    rng = np.random.default_rng(seed)
    frames = [sizes.first_mel_frames, *[sizes.mel_frames] * (chunks - 1)]

    return [rng.normal(size=(1, count, sizes.mel_bins)).astype(np.float32) for count in frames]


def upstream_chunks(model: Any, sizes: ChunkSizes, features: list[np.ndarray]) -> list[np.ndarray]:
    """Upstream's streaming encoder and projectors on consecutive chunks, carrying its own caches between them."""
    import torch

    prompt = torch.tensor([model.config.default_prompt_id])
    caches: dict[str, Any] = {"past_key_values": None, "padding_cache": None}
    encoded = []
    with torch.inference_mode():
        for chunk in features:
            output = model.get_audio_features(
                torch.from_numpy(chunk),
                prompt_ids=prompt,
                use_cache=True,
                num_lookahead_tokens=sizes.lookahead,
                output_attention_mask=False,
                **caches,
            )
            caches = {"past_key_values": output.past_key_values, "padding_cache": output.padding_cache}
            encoded.append(output.pooler_output.numpy())

    return encoded


def encoder_chunks(
    path: Path, sizes: ChunkSizes, features: list[np.ndarray], prompt: int, threads: int
) -> list[np.ndarray]:
    """The exported encoder on consecutive chunks, feeding each state output back as the next call's input."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    # The check measures the graph the compiler receives, without ONNX Runtime's own rewrites.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    inputs = {name: np.zeros(shape, np.float32) for name, shape in sizes.encoder_inputs().items()}
    inputs[LANGUAGE][..., prompt] = 1
    feedback = sizes.state_feedback()
    encoded = []

    for index, chunk in enumerate(features):
        inputs.update(chunk_inputs(sizes, index, chunk))

        outputs = dict(zip(sizes.encoder_outputs(), session.run(None, inputs), strict=True))

        encoded.append(outputs[ENCODED])
        inputs.update({name: outputs[output] for output, name in feedback.items()})
        inputs[FEATURE_STATE] = feature_state(sizes, chunk)

    return encoded


def chunk_inputs(sizes: ChunkSizes, index: int, chunk: np.ndarray) -> dict[str, np.ndarray]:
    """The inputs an application builds for a recording's call `index` from that chunk's log-mel features."""
    inputs = sizes.encoder_inputs()
    features = np.zeros(inputs[FEATURES], np.float32)
    features[:, sizes.mel_frames - chunk.shape[1] :] = chunk

    mask = np.ones(inputs[SUBSAMPLING_MASK], np.float32)
    if index == 0:
        mask[:, :, sizes.first_chunk_zero_mask_rows] = 0

    # The key slots earlier chunks have not filled yet come first.
    empty_slots = sizes.history_frames - min(index * sizes.chunk_frames, sizes.history_frames)
    bias = np.zeros(inputs[ATTENTION_BIAS], np.float32)
    bias[..., :empty_slots] = MASKED_SCORE

    return {FEATURES: features, SUBSAMPLING_MASK: mask, ATTENTION_BIAS: bias}


def feature_state(sizes: ChunkSizes, chunk: np.ndarray) -> np.ndarray:
    """The first subsampling convolution's state for the next call: the chunk's last feature frame, padded."""
    state = np.zeros(sizes.encoder_inputs()[FEATURE_STATE], np.float32)
    left_padding = SUBSAMPLING_KERNEL - 1
    state[..., left_padding : left_padding + sizes.mel_bins] = chunk[:, -1]

    return state


def compare_with_upstream(expected: list[np.ndarray], actual: list[np.ndarray], atol: float) -> list[float]:
    """Require each chunk's `encoded` to match upstream within atol and return each chunk's largest error."""
    errors = []
    for index, (want, got) in enumerate(zip(expected, actual, strict=True), start=1):
        np.testing.assert_allclose(got, want, rtol=0, atol=atol, err_msg=f"{ENCODED} of chunk {index}")
        errors.append(float(np.max(np.abs(got - want))))

    return errors


def frontend_arrays(directory: Path) -> dict[str, np.ndarray]:
    """The mel filters and the analysis window of the upstream feature extractor, as float32 arrays."""
    import torch
    from transformers import AutoProcessor

    extractor = AutoProcessor.from_pretrained(directory, local_files_only=True).feature_extractor

    return {
        "mel_filters": extractor.mel_filters.to(torch.float32).numpy(),
        # The extractor builds this window inside its STFT call and keeps no copy of it.
        "window": torch.hann_window(extractor.win_length, periodic=False, dtype=torch.float32).numpy(),
    }


def write_application_files(checkpoint_dir: Path, converted_dir: Path) -> None:
    """Write upstream's tokenizer and processor configuration as they are, and the log-mel frontend arrays."""
    for name in (TOKENIZER_FILE, PROCESSOR_CONFIG_FILE):
        shutil.copyfile(checkpoint_dir / name, converted_dir / name)

    np.savez(converted_dir / FRONTEND_FILE, **frontend_arrays(checkpoint_dir))


def publish_outputs(converted_dir: Path, output_dir: Path, declared_outputs: Sequence[str]) -> None:
    """Move every declared conversion output, and the encoder's external weights, into a new output_dir."""
    names = [*declared_outputs, ENCODER_WEIGHTS_FILE]
    missing = [name for name in names if not (converted_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"the conversion did not write {', '.join(missing)} in {converted_dir}")

    output_dir.mkdir()
    for name in names:
        (converted_dir / name).rename(output_dir / name)
