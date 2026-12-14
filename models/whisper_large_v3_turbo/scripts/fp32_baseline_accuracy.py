"""Score the FP32 Whisper Large v3 Turbo checkpoint on FLEURS English test with OpenAI's standard Whisper decoding.

Run it from the repository root, on a host with PyTorch and transformers installed, with the checkpoint files that
compilation.source in model.yaml pins downloaded into one folder:

    PYTHONPATH=tools python models/whisper_large_v3_turbo/scripts/fp32_baseline_accuracy.py --checkpoint <folder> \\
        --dataset fleurs-en-us-test=<extracted dataset> --output fp32-baseline.json

This script runs the checkpoint in FP32 with transformers using OpenAI's standard decoding: beam search (5 beams),
timestamps, automatic language detection, and temperature fallback on repetitive or low-confidence windows. The
log-mel features of one 30 s window, the recording order and the scorer match accuracy.py.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import accuracy
import numpy as np
from model_inputs import fleurs
from model_report import speech_accuracy, speech_error_rates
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
    parser.add_argument("--dataset", required=True, help=f"{accuracy.DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="JSON file for the metrics and transcripts")
    parser.add_argument("--threads", type=int, default=8, help="PyTorch CPU threads")
    parser.add_argument("--limit", type=int, help="score a seeded sample of recordings")
    args = parser.parse_args()
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != accuracy.DATASET or not separator:
        parser.error(f"--dataset must be {accuracy.DATASET}=<directory>")

    dataset = Path(dataset_dir)
    available = fleurs.recordings(dataset)
    recordings = fleurs.sample(available, args.limit)
    audio = (fleurs.read_audio(dataset, recording) for recording in recordings)
    with FP32Transcriber(args.checkpoint.resolve(strict=True), args.threads) as transcriber:
        transcripts, inference_seconds = speech_accuracy.transcribe_recordings(
            transcriber.transcribe, audio, total=len(recordings)
        )
    references = [recording.transcription for recording in recordings]
    result = {
        "dataset": accuracy.DATASET,
        "split": fleurs.SPLIT,
        "evaluated_samples": len(recordings),
        "available_samples": len(available),
        "precision": "fp32",
        "inference_seconds": round(inference_seconds, 1),
        "metrics": speech_error_rates.error_rates(references, transcripts, accuracy.TRANSCRIPT_LANGUAGE),
        "transcripts": [
            dict(file=recording.filename, reference=recording.transcription, transcript=text)
            for recording, text in zip(recordings, transcripts, strict=True)
        ],
    }
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({name: round(value, 4) for name, value in result["metrics"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
