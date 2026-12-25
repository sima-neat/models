"""Score Cohere Transcribe 2.0 Nano on FLEURS English test and LibriSpeech test-other on a DevKit.

See docs/getting-started.md for setup. Transcribe each recording with an English prompt, report normalized
WER and CER and WER as written, and apply the seeded sample limit separately to each dataset.
"""

# Adapted from models/parakeet_tdt_0_6b_v3/scripts/accuracy.py.

from __future__ import annotations

import functools
from pathlib import Path
from types import ModuleType
from typing import Any

from inference import CohereTranscribe_2_0_Nano
from model_inputs import fleurs, librispeech, subset
from model_inputs.package import model_package, runtime_directory
from model_report import speech_accuracy, speech_error_rates, speech_timing
from model_report.accuracy import parse_mpk
from utils.accuracy_helpers import parse_args, save_report

# The reader of each dataset model.yaml declares, by the dataset's name.
DATASETS: dict[str, ModuleType] = {"fleurs-en-us-test": fleurs, "librispeech-val": librispeech}
# Use the same language for the decoder prompt and the reference normalization.
TRANSCRIPT_LANGUAGE = "en"

# A recording of either dataset. Both readers give its filename, reference transcription and sample count.
Recording = fleurs.Recording | librispeech.Recording


def load_dataset(name: str, dataset_dir: Path, limit: int | None) -> tuple[list[Recording], int]:
    available = DATASETS[name].recordings(dataset_dir)
    # --limit caps each dataset, and one with fewer recordings is scored whole, so FLEURS stays whole beside a
    # capped LibriSpeech.
    recordings = subset.sample(available, None if limit is None else min(limit, len(available)))

    return recordings, len(available)


def predict(
    transcriber: CohereTranscribe_2_0_Nano, name: str, dataset_dir: Path, recordings: list[Recording]
) -> tuple[list[str], float]:
    transcribe = functools.partial(transcriber.transcribe, language=TRANSCRIPT_LANGUAGE)
    audio = (DATASETS[name].read_audio(dataset_dir, recording) for recording in recordings)

    return speech_accuracy.transcribe_recordings(
        speech_timing.timed_transcribe(transcribe), audio, total=len(recordings)
    )


def evaluate(
    name: str, recordings: list[Recording], available: int, transcripts: list[str], inference_seconds: float
) -> dict[str, Any]:
    references = [recording.transcription for recording in recordings]

    return {
        "metrics": speech_error_rates.error_rates(references, transcripts, TRANSCRIPT_LANGUAGE),
        "split": DATASETS[name].SPLIT,
        "evaluated_samples": len(recordings),
        "available_samples": available,
        "details": {"inference_seconds": round(inference_seconds, 1)},
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(__doc__, DATASETS, argv)
    mpk = parse_mpk(args.mpk).resolve(strict=True)
    runtime_dir = runtime_directory(
        mpk, args.resources, component="model", folder="model", marker="runtime_config.json"
    )

    samples = {name: load_dataset(name, dataset_dir, args.limit) for name, dataset_dir in args.datasets.items()}

    results = {}
    with (
        model_package("cohere_transcribe_2_0_nano", {"model": mpk}, {"model": runtime_dir}) as model_package_dir,
        CohereTranscribe_2_0_Nano(model_package_dir) as transcriber,
    ):
        for name, (recordings, available) in samples.items():
            transcripts, inference_seconds = predict(transcriber, name, args.datasets[name], recordings)
            results[name] = evaluate(name, recordings, available, transcripts, inference_seconds)

    save_report(args.output, results)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
