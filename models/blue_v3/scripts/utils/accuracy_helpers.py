"""Support accuracy.py and baseline_accuracy.py for BlueV3: the speech recognizer and the command line."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from inference import cpu_session
from model_report.performance import parse_mpks

DATASET = "fleurs-en-us-test"
COMPONENTS = ("vector_estimator", "vocoder")
RECOGNIZER_SAMPLE_RATE_HZ = 16_000


class Recognizer:
    """Wav2Vec2 Base 960h with 4-bit ONNX weights, float activations and greedy CTC decoding."""

    def __init__(self, runtime_dir: Path) -> None:
        self.session = cpu_session(runtime_dir / "scorer.onnx")
        vocabulary = json.loads((runtime_dir / "scorer_vocab.json").read_text(encoding="utf-8"))
        self.tokens = {index: token for token, index in vocabulary.items()}

    def transcribe(self, waveform: np.ndarray, sample_rate: int) -> str:
        import soxr

        samples = soxr.resample(waveform, sample_rate, RECOGNIZER_SAMPLE_RATE_HZ)
        normalized = (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)
        (logits,) = self.session.run(None, {"input_values": normalized[None]})

        return ctc_text(logits, self.tokens)


def ctc_text(logits: np.ndarray, tokens: dict[int, str]) -> str:
    """Decode [1, time, tokens] logits. Repeats collapse before blanks go, so a blank separates two equal letters."""
    if logits.ndim != 3 or logits.shape[::2] != (1, len(tokens)) or not np.isfinite(logits).all():
        raise ValueError(f"expected finite logits of shape (1, time, {len(tokens)}), got {logits.shape}")

    letters = (tokens[index] for index, _ in itertools.groupby(logits[0].argmax(axis=1)))
    return "".join(letter for letter in letters if letter not in {"<pad>", "<s>", "</s>"}).replace("|", " ").strip()


def parse_args(description: str | None, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=path, for each component")
    parser.add_argument("--resources", type=Path, help="directory holding the package's blue_v3 folder")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many unique prompts")
    args = parser.parse_args(argv)

    args.mpks = parse_mpks(args.mpk, COMPONENTS)
    name, _, directory = args.dataset.partition("=")
    if name != DATASET or not directory:
        parser.error(f"--dataset must be {DATASET}=<directory>, not {args.dataset!r}")
    args.dataset_dir = Path(directory)

    return args
