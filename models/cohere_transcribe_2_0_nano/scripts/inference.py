"""Transcribe mono 16 kHz audio with Cohere Transcribe 2.0 Nano on a DevKit.
See docs/getting-started.md for setup and commands.
"""

# Package loading and the WAV command follow models/parakeet_tdt_0_6b_v3/scripts/inference.py.

from __future__ import annotations

import argparse
import contextlib
import json
import math
import wave
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.fft import rfft
from tokenizers import Tokenizer

# The FP32 transcriber reuses the frontend and decoder on hosts without PyNeat.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


# Added inside the logarithm and to the standard deviation, as transformers' CohereAsrFeatureExtractor does.
LOG_GUARD = np.float32(2**-24)
NORMALIZATION_EPSILON = np.float32(1e-5)
# Samples of each stretch whose loudness the clip split compares, the feature extractor's default.
SPLIT_WINDOW_SAMPLES = 1600
# The decoder prompt slots: the language of the speech, and verbatim text with its disfluencies.
TRANSCRIPT_MODE = "verbatim"
# Languages whose clip texts join without a space, as CohereAsrV2Processor joins them.
UNSPACED_LANGUAGES = {"ja", "zh"}
# How long one encoder call may take before the run stops with an error.
ENCODER_TIMEOUT_MS = 60_000
# ONNX Runtime threads inside one operator of the decoder step, which runs once per token. On a Modalix DevKit
# the step takes 29.5 ms on 2 threads, 21.2 ms on 4 and 23.6 ms on 8.
CPU_THREADS = 4


class CohereTranscribe_2_0_Nano:
    """Use infer() for one clip or transcribe() to split and join a recording at quiet points."""

    SAMPLE_RATE_HZ = 16_000

    def __init__(self, model_package_dir: str | Path) -> None:
        package = Path(model_package_dir)
        mpk = self._find_mpk(package)
        runtime_dir = package / "model"
        self.config, self.processor, self.frontend, self.tokenizer = self._load_assets(runtime_dir)

        options = ort.SessionOptions()
        options.intra_op_num_threads = CPU_THREADS
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(runtime_dir / "decoder_cpu_int8.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.decoder = _Decoder(session, self.config)
        self.model = pyneat.Model(str(mpk))
        self.runner: Any | None = None

    def __enter__(self) -> CohereTranscribe_2_0_Nano:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        runner, self.runner = self.runner, None
        if runner is not None:
            runner.close()

    def infer(
        self,
        clip: np.ndarray,
        *,
        language: str = "en",
        on_stage_end: Callable[[str], None] | None = None,
    ) -> str:
        """Return the transcript of one 16 kHz mono float32 clip of up to 35 seconds."""
        prompt = prompt_tokens(self.processor, self.tokenizer, language)
        clip = np.asarray(clip, dtype=np.float32)
        maximum = self.config["mel_frames"] * self.config["hop_length"]
        if clip.ndim != 1 or not 0 < len(clip) <= maximum or not np.isfinite(clip).all():
            raise ValueError(f"expected 1 to {maximum} finite mono PCM samples, found shape {clip.shape}")

        features = self._features(clip)
        inputs = encoder_inputs(self.config, features)
        if on_stage_end is not None:
            on_stage_end("features")

        cross_states = self.encode(inputs)
        if on_stage_end is not None:
            on_stage_end("encoder")

        valid_rows = math.ceil(len(features) / self.config["subsampling_factor"])
        tokens = self.decoder.decode(cross_states, valid_rows, prompt)

        return self.tokenizer.decode(tokens, skip_special_tokens=True).strip()

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: str = "en",
        on_stage_end: Callable[[str], None] | None = None,
    ) -> Iterator[str]:
        """Yield cumulative text after each clip of a mono 16 kHz float32 recording."""
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
            raise ValueError(f"expected finite mono PCM samples, found shape {audio.shape}")

        separator = "" if language in UNSPACED_LANGUAGES else " "
        texts = []
        for start, end in clip_bounds(audio, self.frontend):
            text = self.infer(audio[start:end], language=language, on_stage_end=on_stage_end)
            if text:
                texts.append(text)
            yield separator.join(texts)

    @property
    def clip_seconds(self) -> float:
        return self.config["mel_frames"] * self.config["hop_length"] / self.config["sample_rate"]

    def encoder_tensors(self, clip: np.ndarray) -> list[Any]:
        return self._input_tensors(encoder_inputs(self.config, self._features(clip)))

    def encode(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """Return the FP32 cross-attention keys and values for one clip."""
        tensors = self._input_tensors(inputs)
        if self.runner is None:
            run_options = pyneat.RunOptions()
            run_options.output_memory = pyneat.OutputMemory.Owned
            self.runner = self.model.build(tensors, run_options=run_options)

        try:
            outputs = self.runner.run(tensors, timeout_ms=ENCODER_TIMEOUT_MS)
            if len(outputs) != len(self.config["outputs"]):
                raise RuntimeError(
                    f"the encoder returned {len(outputs)} tensors within {ENCODER_TIMEOUT_MS} ms, "
                    f"expected {len(self.config['outputs'])}"
                )

            return encoded_rows(self.config, outputs[0].to_numpy(copy=False))
        except BaseException:
            # A timed-out runner may still have a request in flight.
            with contextlib.suppress(Exception):
                self.close()
            raise

    def _features(self, clip: np.ndarray) -> np.ndarray:
        # The sample standard deviation needs at least two frames.
        minimum = 2 * self.config["hop_length"]
        if len(clip) < minimum:
            clip = np.pad(clip, (0, minimum - len(clip)))

        return log_mel(clip, self.frontend)

    def _input_tensors(self, inputs: dict[str, np.ndarray]) -> list[Any]:
        # Neat uses HWC as the axis semantic for batched NHWC tensors.
        return [
            pyneat.Tensor.from_numpy(inputs[port["name"]], copy=True, layout=pyneat.TensorLayout.HWC)
            for port in self.config["inputs"]
        ]

    @staticmethod
    def _find_mpk(model_package_dir: Path) -> Path:
        mpks = list(model_package_dir.glob("*_mpk.tar.gz"))
        if len(mpks) != 1:
            raise ValueError(f"expected one *_mpk.tar.gz in {model_package_dir}, found {len(mpks)}")

        return mpks[0]

    @classmethod
    def _load_assets(cls, package: Path) -> tuple[dict, dict, dict, Tokenizer]:
        config = json.loads((package / "runtime_config.json").read_text(encoding="utf-8"))
        if config["sample_rate"] != cls.SAMPLE_RATE_HZ:
            raise ValueError(f"expected {cls.SAMPLE_RATE_HZ} Hz audio, found {config['sample_rate']} Hz")

        processor = json.loads((package / "processor_config.json").read_text(encoding="utf-8"))
        tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))

        return config, processor, load_frontend(package, processor), tokenizer


class _Decoder:
    """Decode one clip greedily with a fresh attention cache."""

    def __init__(self, session: ort.InferenceSession, config: dict) -> None:
        self.session, self.config = session, config

    def decode(self, cross_states: np.ndarray, valid_rows: int, prompt: list[int]) -> list[int]:
        """Return generated token IDs, excluding the prompt and end token."""
        config = self.config
        masked = np.float32(config["masked_attention_bias"])
        keys = np.zeros(config["key_cache_shape"], np.float32)
        values = np.zeros(config["value_cache_shape"], np.float32)
        max_tokens = keys.shape[3]
        self_bias = np.full([1, 1, max_tokens], masked, np.float32)
        cross_keys, cross_values = cross_attention_inputs(config, cross_states)
        cross_bias = np.zeros([1, 1, cross_states.shape[1]], np.float32)
        cross_bias[..., valid_rows:] = masked

        sequence = list(prompt)
        position = 0
        while True:
            logits, next_keys, next_values = self.session.run(
                None,
                dict(
                    token=np.array([[sequence[position]]], np.int64),
                    position=np.array([position], np.int64),
                    past_keys=keys,
                    past_values=values,
                    self_bias=self_bias,
                    cross_keys=cross_keys,
                    cross_values=cross_values,
                    cross_bias=cross_bias,
                ),
            )
            keys[..., position], values[:, :, position] = next_keys[..., 0], next_values[:, :, 0]
            self_bias[..., position] = 0
            position += 1
            if position < len(sequence):
                continue

            if not np.isfinite(logits).all():
                raise RuntimeError(f"the decoder returned nonfinite logits at position {position - 1}")
            token = int(logits[0].argmax())
            if token == config["eos_token_id"]:
                break
            sequence.append(token)
            # The sequence, prompt included, holds at most the decoder's max_length tokens, as upstream's generate.
            if len(sequence) == max_tokens:
                break

        return sequence[len(prompt) :]


def log_mel(audio: np.ndarray, frontend: dict) -> np.ndarray:
    """Return normalized (frames, mel bins) features matching CohereAsrFeatureExtractor without dither."""
    transform, hop = frontend["n_fft"], frontend["hop_length"]
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < 2 * hop:
        raise ValueError(f"a clip needs at least {2 * hop} samples to normalize, found {len(audio)}")

    emphasized = np.concatenate((audio[:1], audio[1:] - np.float32(frontend["preemphasis"]) * audio[:-1]))
    emphasized = np.pad(emphasized, transform // 2)
    frames = np.lib.stride_tricks.sliding_window_view(emphasized, transform)[::hop]
    window = np.pad(frontend["window"], (transform - frontend["win_length"]) // 2)
    spectrum = rfft(frames * window, axis=-1)
    power = spectrum.real**2 + spectrum.imag**2

    features = np.log(power @ frontend["mel_filters"].T + LOG_GUARD)[: len(audio) // hop]
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, ddof=1, keepdims=True)

    return ((features - mean) / (std + NORMALIZATION_EPSILON)).astype(np.float32)


def clip_bounds(audio: np.ndarray, frontend: dict) -> list[tuple[int, int]]:
    """Return non-overlapping sample ranges split at each clip's quietest candidate window."""
    rate = frontend["sampling_rate"]
    clip, search = round(frontend["max_audio_clip_s"] * rate), round(frontend["overlap_chunk_second"] * rate)
    bounds, start = [], 0
    while start + clip < len(audio):
        first = start + clip - search
        # Upstream compares 49 windows starting at 30.0 through 34.8 seconds and excludes the final 100 ms.
        stretches = range(first, start + clip - SPLIT_WINDOW_SAMPLES, SPLIT_WINDOW_SAMPLES)
        loudness = [np.sqrt(np.mean(np.square(audio[at : at + SPLIT_WINDOW_SAMPLES]))) for at in stretches]
        # argmin keeps the first of equally quiet stretches, as the upstream loop does.
        bounds.append((start, stretches[int(np.argmin(loudness))]))
        start = bounds[-1][1]
    bounds.append((start, len(audio)))
    return bounds


def encoder_inputs(config: dict, features: np.ndarray) -> dict[str, np.ndarray]:
    """The encoder's three inputs for one clip's features: the features padded to the fixed clip, and the masks and
    attention bias that mark the padding. Matches surgery.padding_inputs."""
    shapes = {port["name"]: port["shape"] for port in config["inputs"]}
    valid = min(config["mel_frames"], len(features))
    padded = np.zeros(shapes["features"], np.float32)
    padded[0, :valid, :, 0] = features[:valid]
    masks = np.zeros(shapes["padding_masks"], np.float32)
    for segment in config["padding_mask_segments"]:
        rows = min(math.ceil(valid / segment["stride"]), segment["frames"])
        masks[:, segment["offset"] : segment["offset"] + rows] = 1
    bias = np.zeros(shapes["attention_bias"], np.float32)
    bias[:, :, math.ceil(valid / config["subsampling_factor"]) :] = config["masked_attention_bias"]
    return {"features": padded, "padding_masks": masks, "attention_bias": bias}


def cross_attention_inputs(config: dict, cross_states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split the encoder's (1, rows, size) output into the decoder's per-layer cross-attention keys, transposed to
    (layer, head, head size, row), and values, (layer, head, row, head size)."""
    layers, heads, head_size, rows = config["cross_keys_shape"]
    per_layer = cross_states[0].reshape(rows, layers, 2, heads, head_size)
    keys = np.ascontiguousarray(per_layer[:, :, 0].transpose(1, 2, 3, 0))
    return keys, np.ascontiguousarray(per_layer[:, :, 1].transpose(1, 2, 0, 3))


def prompt_tokens(processor: dict, tokenizer: Tokenizer, language: str) -> list[int]:
    """The decoder prompt for `language`, as processor_config.json's prompt_template gives it."""
    languages = processor["prompt_slots"]["language"]["values"]
    if language not in languages:
        raise ValueError(f"unsupported language {language!r}, expected one of {languages}")

    slots = {"language": language, "transcript_mode": TRANSCRIPT_MODE}
    tokens = [tokenizer.token_to_id(item.format(**slots)) for item in processor["prompt_template"]]
    if None in tokens:
        raise ValueError(f"the tokenizer lacks a token of the prompt {processor['prompt_template']}")

    return tokens


def load_frontend(package: Path, processor: dict) -> dict:
    """The feature extractor's settings from processor_config.json with the arrays of frontend.npz."""
    settings = processor["feature_extractor"]
    with np.load(package / "frontend.npz") as arrays:
        return {**settings, "mel_filters": arrays["mel_filters"], "window": arrays["window"]}


def encoded_rows(config: dict, values: np.ndarray) -> np.ndarray:
    """One encoder output as a finite float32 array of its declared shape."""
    shape = config["outputs"][0]["shape"]
    encoded = np.array(values, dtype=np.float32)
    if encoded.size != math.prod(shape):
        raise RuntimeError(f"the encoder returned {encoded.shape}, which does not hold the declared {shape}")
    if not np.isfinite(encoded).all():
        raise RuntimeError("the encoder returned nonfinite values")
    return encoded.reshape(shape)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory of the extracted model package"
    )
    parser.add_argument("--audio", type=Path, required=True, help="mono 16 kHz 16-bit PCM WAV file")
    parser.add_argument("--language", default="en", help="spoken language code, such as en or ja (default: en)")
    args = parser.parse_args(argv)

    try:
        with wave.open(str(args.audio), "rb") as stream:
            channels, width, rate = stream.getnchannels(), stream.getsampwidth(), stream.getframerate()
            if (channels, width, rate) != (1, 2, CohereTranscribe_2_0_Nano.SAMPLE_RATE_HZ):
                parser.error(
                    f"{args.audio}: expected mono 16-bit PCM at 16000 Hz, got {channels} ch, {8 * width}-bit, {rate} Hz"
                )
            audio = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768.0

        with CohereTranscribe_2_0_Nano(args.model_package_dir) as transcriber:
            transcript = ""
            for text in transcriber.transcribe(audio, language=args.language):
                transcript = text
    except (OSError, ValueError, wave.Error) as error:
        parser.error(str(error))

    print(transcript)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
