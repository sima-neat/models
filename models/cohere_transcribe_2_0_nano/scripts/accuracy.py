"""Score Cohere Transcribe 2.0 Nano on FLEURS English test and LibriSpeech test-other.

Usage: PYTHONPATH=tools python accuracy.py --mpk model=<encoder archive> --resources <package> \
    --dataset fleurs-en-us-test=<extracted dataset> --dataset librispeech-val=<extracted dataset> \
    --output <directory> [--limit 1000]

Read each split in filename order with model_inputs.fleurs or model_inputs.librispeech. With --limit, draw a
seeded sample from each split and keep the whole split when it has fewer recordings. model_report.speech_accuracy
transcribes each recording separately. model_report.speech_error_rates scores the word and character error rates
after English normalization and the word error rate as written.

Transcriber runs the model: the clip split and the log-mel frontend, the encoder through the Model API one clip at a
time, and greedy decoding with the INT8 decoder step on the CPU, prompted with the recording's language. Every size
it uses comes from the package's runtime_config.json and processor_config.json, which convert.py publishes.
performance.py runs the model with the same code, and tests/test_speech_models.py fails when the two differ.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import model_report
import numpy as np
from model_inputs import fleurs, librispeech, subset
from model_report import speech_accuracy, speech_error_rates
from model_report.speech_transcript import StageClock, Step

DATASETS: dict[str, ModuleType] = {"fleurs-en-us-test": fleurs, "librispeech-val": librispeech}
# The language of the speech, which the decoder prompt and the shared normalization both take.
TRANSCRIPT_LANGUAGE = "en"

# From here to runtime_directory, the code that runs the model is the same as in performance.py.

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
ENCODER_TIMEOUT_MS = 60000
# ONNX Runtime threads inside one operator of the decoder step, which runs once per token. On a Modalix DevKit
# the step takes 29.5 ms on 2 threads, 21.2 ms on 4 and 23.6 ms on 8.
CPU_THREADS = 4


def log_mel(audio: np.ndarray, frontend: dict) -> np.ndarray:
    """Normalized log-mel features of one clip, as transformers' CohereAsrFeatureExtractor computes them without
    its dither.

    `frontend` holds the feature extractor's settings from processor_config.json with the `mel_filters` and
    `window` arrays of frontend.npz. Returns (frames, mel bins), one frame per hop of audio.
    """
    from scipy.fft import rfft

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
    """Where CohereAsrFeatureExtractor cuts a recording: whole when it fits one clip, otherwise each clip ends at
    the quietest stretch of the last `overlap_chunk_second` before the clip's longest end. Clips do not overlap."""
    rate = frontend["sampling_rate"]
    clip, search = round(frontend["max_audio_clip_s"] * rate), round(frontend["overlap_chunk_second"] * rate)
    bounds, start = [], 0
    while start + clip < len(audio):
        first = start + clip - search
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


class Decoder:
    """Greedy decoding of one clip with the INT8 decoder step: the prompt, then one token per step until the end
    token or the decoder's longest sequence."""

    def __init__(self, session: Any, config: dict, prompt: list[int]) -> None:
        self.session, self.config, self.prompt = session, config, prompt

    def decode(self, cross_states: np.ndarray, valid_rows: int) -> list[int]:
        """The text tokens of one clip, from its cross-attention keys and values and its count of encoded rows that
        hold audio."""
        config = self.config
        masked = np.float32(config["masked_attention_bias"])
        keys = np.zeros(config["key_cache_shape"], np.float32)
        values = np.zeros(config["value_cache_shape"], np.float32)
        max_tokens = keys.shape[3]
        self_bias = np.full([1, 1, max_tokens], masked, np.float32)
        cross_keys, cross_values = cross_attention_inputs(config, cross_states)
        cross_bias = np.zeros([1, 1, cross_states.shape[1]], np.float32)
        cross_bias[..., valid_rows:] = masked
        sequence = list(self.prompt)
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
            token = int(logits[0].argmax())
            if token == config["eos_token_id"]:
                break
            sequence.append(token)
            # The sequence, prompt included, holds at most the decoder's max_length tokens, as upstream's generate.
            if len(sequence) == max_tokens:
                break
        return sequence[len(self.prompt) :]


class Transcriber:
    """The loaded package: one encoder Model and its runner, the CPU decoder step, the tokenizer and the frontend.
    Call transcribe() for each recording."""

    def __init__(self, mpk: Path, package: Path, language: str) -> None:
        import onnxruntime as ort
        import pyneat
        from tokenizers import Tokenizer

        self.pyneat = pyneat
        package = Path(package)
        self.config = json.loads((package / "runtime_config.json").read_text(encoding="utf-8"))
        self.frontend = load_frontend(package)
        self.tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
        self.language = language
        options = ort.SessionOptions()
        options.intra_op_num_threads = CPU_THREADS
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(package / "decoder_cpu_int8.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.decoder = Decoder(session, self.config, prompt_tokens(package, self.tokenizer, language))
        self.model = pyneat.Model(str(mpk))
        self.runner = None

    def close(self) -> None:
        if self.runner is not None:
            self.runner.close()

    def __enter__(self) -> Transcriber:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def encode(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """One clip through the encoder: FP32 arrays in, the (1, rows, size) FP32 cross-attention keys and values
        out. The package casts to and from BF16 itself."""
        pyneat = self.pyneat
        # Neat uses HWC as the axis semantic for both HWC and batched NHWC tensors.
        tensors = [
            pyneat.Tensor.from_numpy(
                np.ascontiguousarray(inputs[port["name"]], dtype=np.float32), copy=True, layout=pyneat.TensorLayout.HWC
            )
            for port in self.config["inputs"]
        ]
        if self.runner is None:
            run_options = pyneat.RunOptions()
            run_options.output_memory = pyneat.OutputMemory.Owned
            self.runner = self.model.build(tensors, run_options=run_options)
        outputs = self.runner.run(tensors, timeout_ms=ENCODER_TIMEOUT_MS)
        if len(outputs) != len(self.config["outputs"]):
            raise RuntimeError(
                f"the encoder returned {len(outputs)} tensors within {ENCODER_TIMEOUT_MS} ms, "
                f"expected {len(self.config['outputs'])}"
            )
        return encoded_rows(self.config, outputs[0].to_numpy(copy=False))

    def transcribe(self, audio: np.ndarray) -> Iterator[Step]:
        """Yield a Step after each clip: the text so far, which gains the clip's text, and the seconds the clip's
        features, encoder call and decoding took."""
        clock = StageClock()
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError("expected finite mono PCM samples")
        separator = "" if self.language in UNSPACED_LANGUAGES else " "
        texts = []
        for start, end in clip_bounds(audio, self.frontend):
            # A clip may hold too few samples to normalize.
            clip = np.pad(audio[start:end], (0, max(0, 2 * self.config["hop_length"] - (end - start))))
            features = log_mel(clip, self.frontend)
            clock.mark("features")
            cross_states = self.encode(encoder_inputs(self.config, features))
            clock.mark("encoder")
            tokens = self.decoder.decode(cross_states, math.ceil(len(features) / self.config["subsampling_factor"]))
            texts.append(self.tokenizer.decode(tokens, skip_special_tokens=True).strip())
            yield clock.step(separator.join(text for text in texts if text))


def prompt_tokens(package: Path, tokenizer: Any, language: str) -> list[int]:
    """The decoder prompt for `language`, as processor_config.json's prompt_template gives it."""
    processor = json.loads((Path(package) / "processor_config.json").read_text(encoding="utf-8"))
    if language not in processor["prompt_slots"]["language"]["values"]:
        raise ValueError(f"the model transcribes none of {language}")
    slots = {"language": language, "transcript_mode": TRANSCRIPT_MODE}
    tokens = [tokenizer.token_to_id(item.format(**slots)) for item in processor["prompt_template"]]
    if None in tokens:
        raise ValueError(f"the tokenizer lacks a token of the prompt {processor['prompt_template']}")
    return tokens


def load_frontend(package: Path) -> dict:
    """The feature extractor's settings from processor_config.json with the arrays of frontend.npz."""
    settings = json.loads((Path(package) / "processor_config.json").read_text(encoding="utf-8"))["feature_extractor"]
    with np.load(Path(package) / "frontend.npz") as arrays:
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


def runtime_directory(mpk: Path, resources: Path | None = None) -> Path:
    """The folder holding runtime_config.json and the CPU decoder.

    The accuracy runner passes it as --resources. The performance runner passes the model's pinned resources there
    instead, and the compiled runtime files sit beside the encoder archive.
    """
    roots = [Path(resources)] if resources else []
    roots.append(Path(mpk).parent)
    for root in roots:
        for candidate in (root, root / "model"):
            if (candidate / "runtime_config.json").is_file():
                return candidate
    raise FileNotFoundError(f"runtime_config.json is in none of {', '.join(str(root) for root in roots)}")


def parse_mpks(values: list[str]) -> Path:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(mpks) != len(values) or set(mpks) != {"model"}:
        raise SystemExit("--mpk must name exactly model=<path>")
    return Path(mpks["model"])


def parse_datasets(values: list[str], parser: argparse.ArgumentParser) -> dict[str, Path]:
    """Each --dataset as <name>=<directory>, for the names model.yaml declares, each at most once."""
    datasets: dict[str, Path] = {}
    for value in values:
        name, _, directory = value.partition("=")
        if name not in DATASETS or not directory:
            parser.error(f"--dataset must be <name>=<directory> with a name among {', '.join(DATASETS)}, not {value!r}")
        if name in datasets:
            parser.error(f"--dataset names {name} twice")
        datasets[name] = Path(directory)
    return datasets


def score(
    transcriber: Transcriber, name: str, dataset: Path, limit: int | None
) -> tuple[dict[str, Any], list[tuple[Any, str]]]:
    """One dataset's report entry, and each scored recording with its transcript.

    `transcriber` is a Transcriber, or fp32_baseline_accuracy.py's FP32Transcriber with the same transcribe().
    """
    reader = DATASETS[name]
    available = reader.recordings(dataset)
    # Keep all 647 FLEURS recordings when the sample limit exceeds the split size.
    recordings = subset.sample(available, None if limit is None else min(limit, len(available)))
    audio = (reader.read_audio(dataset, recording) for recording in recordings)
    transcripts, inference_seconds = speech_accuracy.transcribe_recordings(
        transcriber.transcribe, audio, total=len(recordings)
    )
    references = [recording.transcription for recording in recordings]
    entry = {
        "metrics": speech_error_rates.error_rates(references, transcripts, TRANSCRIPT_LANGUAGE),
        "split": reader.SPLIT,
        "evaluated_samples": len(recordings),
        "available_samples": len(available),
        "details": {"inference_seconds": round(inference_seconds, 1)},
    }
    return entry, list(zip(recordings, transcripts, strict=True))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--resources", type=Path, help="the package folder that holds the runtime files")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=DIRECTORY",
        help=f"one per dataset to score, among {', '.join(DATASETS)}",
    )
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many recordings of each dataset")
    args = parser.parse_args(argv)
    datasets = parse_datasets(args.dataset, parser)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    mpk = parse_mpks(args.mpk).resolve(strict=True)
    package = runtime_directory(mpk, args.resources.resolve(strict=True) if args.resources else None)

    with Transcriber(mpk, package, TRANSCRIPT_LANGUAGE) as transcriber:
        results = {name: score(transcriber, name, dataset, args.limit)[0] for name, dataset in datasets.items()}
    report = model_report.from_accuracy(results)
    report.save(args.output)
    measured = {
        name: {metric: round(value, 4) for metric, value in result["metrics"].items()}
        for name, result in report.document["datasets"].items()
    }
    print(json.dumps(measured))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
