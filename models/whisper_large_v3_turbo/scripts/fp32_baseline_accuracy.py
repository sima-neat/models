"""Score the FP32 Whisper Large v3 Turbo checkpoint on FLEURS English test, LibriSpeech test-other and FLEURS Japanese
test with OpenAI's standard Whisper decoding.

Run it from the repository root, on a host with PyTorch and transformers installed, with the checkpoint files that
compilation.source in model.yaml pins downloaded into one folder, and one --dataset per set to score:

    PYTHONPATH=tools python models/whisper_large_v3_turbo/scripts/fp32_baseline_accuracy.py --checkpoint <folder> \\
        --dataset librispeech-val=<extracted dataset> --output fp32-baseline.json

This script runs the checkpoint in FP32 with transformers using OpenAI's standard decoding: beam search (5 beams),
timestamps, automatic language detection, and temperature fallback on repetitive or low-confidence windows. The
log-mel features of one 30 s window, the recording order, the recordings left out as longer than the window, the
--limit sample of each dataset and the scorer are the ones accuracy.py uses.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import accuracy
import numpy as np
from model_inputs import fleurs
from model_report.speech_transcript import StageClock, Step

# OpenAI Whisper's standard decoding: beam search with timestamps and temperature fallback for repetition loops.
DECODE_OPTIONS = {
    "task": "transcribe",
    "return_timestamps": True,
    "num_beams": 5,
    "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "compression_ratio_threshold": 2.4,
    "logprob_threshold": -1.0,
    "no_speech_threshold": 0.6,
}


class FP32Transcriber:
    """The FP32 checkpoint on the host with OpenAI's standard Whisper decoding. Call transcribe() per recording."""

    def __init__(self, checkpoint: Path, threads: int) -> None:
        import torch
        from transformers import AutoTokenizer, WhisperFeatureExtractor, WhisperForConditionalGeneration

        torch.set_num_threads(threads)
        self.torch = torch
        self.features = WhisperFeatureExtractor.from_pretrained(checkpoint)
        self.window_seconds = self.features.n_samples / self.features.sampling_rate
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        self.model = WhisperForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32).eval()

    def __enter__(self) -> FP32Transcriber:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def transcribe(self, audio: np.ndarray) -> Iterator[Step]:
        """Yield one Step with the recording's whole transcript.

        Raises:
            ValueError: the recording is longer than the window, so its transcript would miss the rest.
        """
        if len(audio) > self.window_seconds * fleurs.SAMPLE_RATE:
            raise ValueError(
                f"a recording of {len(audio) / fleurs.SAMPLE_RATE:.1f} s is longer than the "
                f"{self.window_seconds:g} s window the deployment transcribes"
            )
        clock = StageClock()
        with self.torch.inference_mode():
            # Seed each recording so temperature fallback stays reproducible.
            self.torch.manual_seed(0)
            features = self.features(audio, sampling_rate=fleurs.SAMPLE_RATE, return_tensors="pt").input_features
            tokens = self.model.generate(features, **DECODE_OPTIONS)
        yield clock.step_without_stages(self.tokenizer.decode(tokens[0], skip_special_tokens=True).strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="folder with the pinned checkpoint files")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=DIRECTORY",
        help=f"one per dataset to score, among {', '.join(accuracy.DATASETS)}",
    )
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics and transcripts")
    parser.add_argument("--threads", type=int, default=8, help="PyTorch CPU threads")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many recordings of each dataset")
    args = parser.parse_args()
    datasets = accuracy.parse_datasets(args.dataset, parser)

    with FP32Transcriber(args.checkpoint.resolve(strict=True), args.threads) as transcriber:
        scored = {name: accuracy.score(transcriber, name, dataset, args.limit) for name, dataset in datasets.items()}
    result = {
        name: {
            **entry,
            "precision": "fp32",
            "transcripts": [
                dict(file=recording.filename, reference=recording.transcription, transcript=text)
                for recording, text in pairs
            ],
        }
        for name, (entry, pairs) in scored.items()
    }
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                name: {metric: round(value, 4) for metric, value in entry["metrics"].items()}
                for name, (entry, _) in scored.items()
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
