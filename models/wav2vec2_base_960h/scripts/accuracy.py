"""Score the Wav2Vec2 Base 960h package's transcripts of FLEURS English test.

Usage: PYTHONPATH=tools python accuracy.py --mpk model=<encoder archive> --resources <package> \
    --dataset fleurs-en-us-test=<extracted dataset> --output <directory> [--limit 20]

Transcribes each recording of the test split on its own, in filename order, and scores the transcripts against
FLEURS's raw transcriptions, as every speech model does: model_inputs.fleurs reads the recordings,
model_report.speech_accuracy runs them, and model_report.speech_error_rates gives the word and character error
rates after the shared English normalization and the word error rate as written. The latter lowercases text and
replaces punctuation and symbols with spaces, but does not normalize numbers, spelling or contractions.

Transcriber runs the model in overlapping windows: normalization and the convolutional frontend on the CPU, the
encoder through the Model API, and greedy CTC decoding. The window comes from the package's frontend.onnx and the
tokens from its vocab.json. performance.py runs the model with the same code, and tests/test_speech_models.py
fails when the two differ.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator
from pathlib import Path

import model_report
import numpy as np
from model_inputs import fleurs
from model_report import speech_accuracy, speech_error_rates
from model_report.speech_transcript import StageClock, Step

DATASET = "fleurs-en-us-test"
# The language of the references, which the shared normalization needs. The model itself takes none.
TRANSCRIPT_LANGUAGE = "en"

# From here to runtime_directory, the code that runs the model is the same as in performance.py.

# Wav2Vec2's convolutional feature encoder gives one output frame per 320 samples, and its first frame needs 400.
SAMPLES_PER_FRAME = 320
FIRST_FRAME_SAMPLES = 400
# Neighboring windows share this much audio, and each drops the frames of half of it at the shared edge.
OVERLAP_SECONDS = 1
# Added to a window's variance before the square root, as transformers' Wav2Vec2FeatureExtractor does.
NORMALIZATION_EPSILON = 1e-7
# vocab.json's names for the CTC blank and for the space between words.
BLANK_TOKEN = "<pad>"
WORD_DELIMITER = "|"
# How long one encoder call may take before the run stops with an error.
ENCODER_TIMEOUT_MS = 120000
# ONNX Runtime threads inside one operator of the convolutional frontend: one per CPU core of the DevKit.
CPU_THREADS = 8


def frames_with_audio(samples: int, frames: int) -> int:
    """How many of a window's `frames` output frames hold audio, when `samples` of its samples are not padding."""
    return max(0, min(frames, (samples - FIRST_FRAME_SAMPLES) // SAMPLES_PER_FRAME + 1))


class CtcDecoder:
    """Greedy CTC decoding of one recording. It keeps the last frame's token from one window to the next, so a
    token that continues across the boundary counts once."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.symbols = {token: symbol for symbol, token in vocab.items()}
        self.blank = vocab[BLANK_TOKEN]
        self.tokens: list[int] = []
        self.previous: int | None = None

    def step(self, logits: np.ndarray) -> None:
        """Add the tokens of one window's kept frames: `logits` holds one row of token scores per frame."""
        for token in logits.argmax(axis=-1).tolist():
            if token != self.blank and token != self.previous:
                self.tokens.append(token)
            self.previous = token

    def text(self) -> str:
        return "".join(self.symbols[token] for token in self.tokens).replace(WORD_DELIMITER, " ").strip()


class Transcriber:
    """The loaded package: the frontend's CPU graph, the encoder Model and its runner, and the vocabulary.
    Call transcribe() for each recording."""

    def __init__(self, mpk: Path, package: Path) -> None:
        import onnxruntime as ort
        import pyneat

        self.pyneat = pyneat
        package = Path(package)
        self.vocab = json.loads((package / "vocab.json").read_text(encoding="utf-8"))
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = CPU_THREADS
        session_options.inter_op_num_threads = 1
        session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.frontend = ort.InferenceSession(
            str(package / "frontend.onnx"), session_options, providers=["CPUExecutionProvider"]
        )
        # The export fixes the window: frontend.onnx takes (1, samples).
        self.window_samples = self.frontend.get_inputs()[0].shape[1]
        model_options = pyneat.ModelOptions()
        model_options.name_suffix = "_wav2vec2_bench"
        # The encoder takes the frontend's features as one tensor, which Neat must not preprocess as an image.
        model_options.preprocess.kind = pyneat.InputKind.Tensor
        model_options.preprocess.enable = pyneat.AutoFlag.Off
        model_options.preprocess.input_max_width = self.frontend.get_outputs()[0].shape[2]
        self.model = pyneat.Model(str(mpk), model_options)
        self.runner = None

    def close(self) -> None:
        if self.runner is not None:
            self.runner.close()

    def __enter__(self) -> Transcriber:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def encode(self, features: np.ndarray) -> np.ndarray:
        """One window's (1, frames, size) frontend features through the encoder: one row of token scores per
        frame. The package casts to and from BF16 itself."""
        pyneat = self.pyneat
        tensor = pyneat.Tensor.from_numpy(features, copy=False, layout=pyneat.TensorLayout.HWC)
        if self.runner is None:
            self.runner = self.model.build([tensor])
        outputs = self.runner.run([tensor], timeout_ms=ENCODER_TIMEOUT_MS)
        logits = np.asarray(outputs[0].to_numpy(copy=True))
        shape = (features.shape[1], len(self.vocab))
        if logits.size != math.prod(shape):
            raise RuntimeError(f"the encoder returned {logits.shape}, which does not hold the expected {shape}")
        if not np.isfinite(logits).all():
            raise RuntimeError("the encoder returned nonfinite values")
        return logits.reshape(shape)

    def transcribe(self, audio: np.ndarray) -> Iterator[Step]:
        """Yield a Step after each window: the text so far, and the seconds the window's normalization and
        frontend, its encoder call, and its CTC decoding took."""
        clock = StageClock()
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError("expected finite mono PCM samples")
        overlap_samples = OVERLAP_SECONDS * fleurs.SAMPLE_RATE
        hop_samples = self.window_samples - overlap_samples
        edge_frames = overlap_samples // 2 // SAMPLES_PER_FRAME
        decoder = CtcDecoder(self.vocab)
        for start in range(0, len(audio), hop_samples):
            is_last = start + self.window_samples >= len(audio)
            window = audio[start : start + self.window_samples]
            samples = len(window)
            window = np.pad(window, (0, self.window_samples - samples))
            window = (window - window.mean()) / np.sqrt(window.var() + NORMALIZATION_EPSILON)
            features = np.ascontiguousarray(self.frontend.run(None, {"input_values": window[None]})[0])
            clock.mark("features")
            logits = self.encode(features)
            clock.mark("encoder")
            # A window after the first drops its first edge frames, and one before the last stops at frame
            # edge + hop, where the next window's kept frames start.
            first = edge_frames if start else 0
            end = frames_with_audio(samples, len(logits)) if is_last else edge_frames + hop_samples // SAMPLES_PER_FRAME
            decoder.step(logits[first:end])
            yield clock.step(decoder.text())
            if is_last:
                break


def runtime_directory(mpk: Path, resources: Path | None = None) -> Path:
    """The folder holding frontend.onnx and vocab.json.

    The accuracy runner passes it as --resources. The performance runner passes the model's pinned resources there
    instead, and the compiled runtime files sit beside the encoder archive.
    """
    roots = [Path(resources)] if resources else []
    roots.append(Path(mpk).parent)
    for root in roots:
        for candidate in (root, root / "model"):
            if (candidate / "frontend.onnx").is_file() and (candidate / "vocab.json").is_file():
                return candidate
    raise FileNotFoundError(f"frontend.onnx and vocab.json are together in none of {', '.join(map(str, roots))}")


def parse_mpks(values: list[str]) -> Path:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(mpks) != len(values) or set(mpks) != {"model"}:
        raise SystemExit("--mpk must name exactly model=<path>")
    return Path(mpks["model"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--resources", type=Path, help="the package folder that holds the runtime files")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of recordings")
    args = parser.parse_args(argv)
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not separator:
        parser.error(f"--dataset must be {DATASET}=<directory>")
    dataset = Path(dataset_dir)
    mpk = parse_mpks(args.mpk).resolve(strict=True)
    package = runtime_directory(mpk, args.resources.resolve(strict=True) if args.resources else None)

    available = fleurs.recordings(dataset)
    recordings = fleurs.sample(available, args.limit)
    audio = (fleurs.read_audio(dataset, recording) for recording in recordings)
    with Transcriber(mpk, package) as transcriber:
        transcripts, inference_seconds = speech_accuracy.transcribe_recordings(
            transcriber.transcribe, audio, total=len(recordings)
        )
    references = [recording.transcription for recording in recordings]

    report = model_report.from_accuracy(
        {
            dataset_id: {
                "metrics": speech_error_rates.error_rates(references, transcripts, TRANSCRIPT_LANGUAGE),
                "split": fleurs.SPLIT,
                "evaluated_samples": len(recordings),
                "available_samples": len(available),
                "details": {"inference_seconds": round(inference_seconds, 1)},
            },
        }
    )
    report.save(args.output)
    measured = report.document["datasets"][dataset_id]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
