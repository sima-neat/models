"""Score the Fluid Speech Pro Verbatim package's transcripts of FLEURS English test and LibriSpeech test-other.

Usage: PYTHONPATH=tools python accuracy.py --mpk model=<encoder archive> --resources <package> \
    --dataset fleurs-en-us-test=<extracted dataset> --dataset librispeech-val=<extracted dataset> \
    --output <directory> [--limit 2000]

Transcribes each recording of a split on its own, in filename order, and scores the transcripts against the
dataset's own transcriptions, as every speech model does: model_inputs.fleurs and model_inputs.librispeech read
the recordings, model_report.speech_accuracy runs them, and model_report.speech_error_rates gives the word and
character error rates after the shared English normalization and the word error rate as written. --limit caps
each dataset at a seeded sample, and a dataset with fewer recordings is scored whole.

Transcriber runs the model: the log-mel frontend, the encoder through the Model API one window at a time, and
greedy token-and-duration decoding with the INT8 predictor and joiner on the CPU. Every size it uses comes from
the package's runtime_config.json and processor_config.json, which the conversion writes. performance.py runs the
model with the same code, and tests/test_speech_models.py fails when the two differ.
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

# The reader of each dataset model.yaml declares, by the dataset's name.
DATASETS: dict[str, ModuleType] = {"fleurs-en-us-test": fleurs, "librispeech-val": librispeech}
# The language of the references, which the shared normalization needs. The model itself takes none.
TRANSCRIPT_LANGUAGE = "en"

# From here to runtime_directory, the code that runs the model is the same as in performance.py.

# Added inside the logarithm and to the standard deviation, as transformers' ParakeetFeatureExtractor does.
LOG_GUARD = np.float32(2**-24)
NORMALIZATION_EPSILON = np.float32(1e-5)
# How long one encoder call may take before the run stops with an error.
ENCODER_TIMEOUT_MS = 60000
# ONNX Runtime threads inside one operator of the predictor and the joiner, which run once per token.
CPU_THREADS = 2


def log_mel(audio: np.ndarray, frontend: dict) -> np.ndarray:
    """Normalized log-mel features of one window, as transformers' ParakeetFeatureExtractor computes them.

    `frontend` holds the feature extractor's settings from processor_config.json with the `mel_filters` and
    `window` arrays of frontend.npz. Returns (1, frames, mel bins), one frame per hop of audio.
    """
    from scipy.fft import rfft

    transform, hop = frontend["n_fft"], frontend["hop_length"]
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < 2 * hop:
        raise ValueError(f"an audio window needs at least {2 * hop} samples to normalize, found {len(audio)}")
    emphasized = np.concatenate((audio[:1], audio[1:] - np.float32(frontend["preemphasis"]) * audio[:-1]))
    emphasized = np.pad(emphasized, transform // 2)
    frames = np.lib.stride_tricks.sliding_window_view(emphasized, transform)[::hop]
    window = np.pad(frontend["window"], (transform - frontend["win_length"]) // 2)
    spectrum = rfft(frames * window, axis=-1)
    # The square root before the square is the feature extractor's own order of operations.
    power = np.sqrt(spectrum.real**2 + spectrum.imag**2) ** 2
    features = np.log(power @ frontend["mel_filters"].T + LOG_GUARD)[: len(audio) // hop]
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, ddof=1, keepdims=True)
    return ((features - mean) / (std + NORMALIZATION_EPSILON)).astype(np.float32)[None]


def window_bounds(config: dict, index: int, total_samples: int) -> tuple[int, int, int]:
    """First sample, first new sample, and end of window `index` of a recording of `total_samples`."""
    rate = config["sample_rate"]
    target = index * config["chunk_seconds"] * rate
    start = max(0, target - config["left_seconds"] * rate)
    end = min(total_samples, target + (config["chunk_seconds"] + config["right_seconds"]) * rate)
    return start, target, end


def encoder_inputs(config: dict, features: np.ndarray) -> dict[str, np.ndarray]:
    """The encoder's three inputs for one window's features: the features padded to the fixed length, and the
    masks and attention bias that mark the padding. Matches surgery.padding_inputs."""
    shapes = {port["name"]: port["shape"] for port in config["inputs"]}
    valid = min(config["mel_frames"], features.shape[1])
    padded = np.zeros(shapes["features"], np.float32)
    padded[0, :valid, :, 0] = features[0, :valid]
    masks = np.zeros(shapes["padding_masks"], np.float32)
    for segment in config["padding_mask_segments"]:
        rows = min(math.ceil(valid / segment["stride"]), segment["frames"])
        masks[:, segment["offset"] : segment["offset"] + rows] = 1
    bias = np.zeros(shapes["attention_bias"], np.float32)
    bias[:, :, math.ceil(valid / config["subsampling_factor"]) :] = config["masked_attention_bias"]
    return {"features": padded, "padding_masks": masks, "attention_bias": bias}


class Decoder:
    """Greedy token-and-duration decoding that keeps the predictor state and carries a duration that runs past
    one window into the next."""

    def __init__(self, predictor: Any, joiner: Any, config: dict) -> None:
        self.predictor, self.joiner, self.config = predictor, joiner, config
        self.tokens: list[int] = []
        self.hidden = np.zeros(config["predictor_state_shape"], np.float32)
        self.cell = self.hidden.copy()
        self.skip = 0
        self.predict(config["blank_token_id"])

    def predict(self, token: int) -> None:
        self.prediction, self.hidden, self.cell = self.predictor.run(
            None, dict(token=np.array([[token]], np.int64), hidden=self.hidden, cell=self.cell)
        )

    def step(self, encoded: np.ndarray) -> None:
        frame = self.skip
        while frame < encoded.shape[1]:
            advance = 1
            for _ in range(self.config["max_symbols_per_step"]):
                values = self.joiner.run(
                    None, dict(encoder_frame=encoded[:, frame : frame + 1], predictor_output=self.prediction)
                )
                token = int(values[0].argmax())
                duration = int(values[1].argmax())
                if token != self.config["blank_token_id"]:
                    self.tokens.append(token)
                    self.predict(token)
                if duration or token == self.config["blank_token_id"]:
                    advance = max(1, duration)
                    break
            frame += advance
        self.skip = max(0, frame - encoded.shape[1])


class Transcriber:
    """The loaded package: one encoder Model and its runner, the CPU graphs, the tokenizer and the frontend.
    Call transcribe() for each recording."""

    def __init__(self, mpk: Path, package: Path) -> None:
        import onnxruntime as ort
        import pyneat
        from tokenizers import Tokenizer

        self.pyneat = pyneat
        package = Path(package)
        self.config = json.loads((package / "runtime_config.json").read_text(encoding="utf-8"))
        self.frontend = load_frontend(package)
        self.tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = CPU_THREADS
        options.inter_op_num_threads = 1
        self.predictor, self.joiner = (
            ort.InferenceSession(str(package / f"{name}_cpu_int8.onnx"), options, providers=["CPUExecutionProvider"])
            for name in ("predictor", "joiner")
        )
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
        """One window through the encoder: FP32 arrays in, the (1, rows, size) FP32 `encoded` array out. The
        package casts to and from BF16 itself."""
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
        """Yield a Step after each window: the text so far, which gains the text of the window's chunk of new
        audio, and the seconds the window's features, encoder call and decoding took."""
        clock = StageClock()
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError("expected finite mono PCM samples")
        config = self.config
        samples_per_row = config["hop_length"] * config["subsampling_factor"]
        chunk_samples = config["chunk_seconds"] * config["sample_rate"]
        decoder = Decoder(self.predictor, self.joiner, config)
        for index in range(math.ceil(len(audio) / chunk_samples)):
            start, target, end = window_bounds(config, index, len(audio))
            raw = audio[start:end]
            # The last window of a recording may hold too few samples to normalize.
            raw = np.pad(raw, (0, max(0, 2 * config["hop_length"] - len(raw))))
            features = log_mel(raw, self.frontend)
            clock.mark("features")
            encoded = self.encode(encoder_inputs(config, features))
            clock.mark("encoder")
            first = (target - start) // samples_per_row
            # The rows past the window's last feature frame are padding, which the encoder leaves undefined.
            valid_rows = math.ceil(features.shape[1] / config["subsampling_factor"])
            rows = min(chunk_samples // samples_per_row, valid_rows - first)
            decoder.step(encoded[:, first : first + rows])
            yield clock.step(self.tokenizer.decode(decoder.tokens, skip_special_tokens=True))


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
    """The folder holding runtime_config.json and the CPU models.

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
        name, separator, directory = value.partition("=")
        if name not in DATASETS or not separator:
            parser.error(f"--dataset must be <name>=<directory> with a name among {', '.join(DATASETS)}, not {value!r}")
        if name in datasets:
            parser.error(f"--dataset names {name} twice")
        datasets[name] = Path(directory)
    return datasets


def score(
    transcriber: Any, name: str, dataset: Path, limit: int | None
) -> tuple[dict[str, Any], list[tuple[Any, str]]]:
    """One dataset's report entry, and each scored recording with its transcript.

    `transcriber` is a Transcriber, or fp32_baseline_accuracy.py's FP32Transcriber with the same transcribe().
    """
    reader = DATASETS[name]
    available = reader.recordings(dataset)
    # --limit caps each dataset, and one with fewer recordings is scored whole, so FLEURS stays whole beside a
    # capped LibriSpeech.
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
        "--dataset", action="append", required=True, metavar="NAME=DIRECTORY",
        help=f"one per dataset to score, among {', '.join(DATASETS)}",
    )
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many recordings of each dataset")
    args = parser.parse_args(argv)
    datasets = parse_datasets(args.dataset, parser)
    if args.limit is not None and args.limit < 1:
        # Before the model loads, where subset.sample would raise after it.
        parser.error("--limit must be at least 1")
    mpk = parse_mpks(args.mpk).resolve(strict=True)
    package = runtime_directory(mpk, args.resources.resolve(strict=True) if args.resources else None)

    with Transcriber(mpk, package) as transcriber:
        results = {name: score(transcriber, name, dataset, args.limit)[0] for name, dataset in datasets.items()}
    report = model_report.from_accuracy(results)
    report.save(args.output)
    measured = report.document["datasets"]
    print(json.dumps({
        name: {metric: round(value, 4) for metric, value in result["metrics"].items()}
        for name, result in measured.items()
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
