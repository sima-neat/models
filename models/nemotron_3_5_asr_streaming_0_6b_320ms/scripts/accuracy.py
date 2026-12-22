"""Score Nemotron 3.5 ASR Streaming (320 ms) on FLEURS English test, LibriSpeech test-other and FLEURS Japanese test.

See docs/getting-started.md for DevKit setup. Transcribes each dataset in filename order with its language prompt
(en-US or ja-JP) from fresh encoder states, scoring English by WER/CER and Japanese by CER alone. --limit caps each
dataset via seeded sampling.
"""

from __future__ import annotations

import functools
from pathlib import Path
from types import ModuleType
from typing import Any

from inference import Nemotron_3_5_AsrStreaming_0_6b_320ms
from model_inputs import fleurs, librispeech, subset
from model_inputs.package import model_package, runtime_directory
from model_report import speech_accuracy, speech_error_rates, speech_timing
from model_report.accuracy import parse_mpk
from utils.accuracy_helpers import parse_args, save_report

# Reader and language prompt for each declared dataset.
DATASETS: dict[str, tuple[ModuleType, str]] = {
    "fleurs-en-us-test": (fleurs, Nemotron_3_5_AsrStreaming_0_6b_320ms.DEFAULT_LANGUAGE),
    "librispeech-val": (librispeech, Nemotron_3_5_AsrStreaming_0_6b_320ms.DEFAULT_LANGUAGE),
    "fleurs-ja-jp-test": (fleurs, "ja-JP"),
}

# A recording from either reader. Both give its filename, reference transcription and sample count.
Recording = fleurs.Recording | librispeech.Recording


def load_dataset(name: str, dataset_dir: Path, limit: int | None) -> tuple[list[Recording], int]:
    reader, _ = DATASETS[name]
    available = reader.recordings(dataset_dir)
    # Clamp --limit to each dataset's size so a smaller split stays whole when --limit exceeds it.
    recordings = subset.sample(available, None if limit is None else min(limit, len(available)))

    return recordings, len(available)


def predict(
    transcriber: Nemotron_3_5_AsrStreaming_0_6b_320ms, name: str, dataset_dir: Path, recordings: list[Recording]
) -> tuple[list[str], float]:
    reader, language = DATASETS[name]
    audio = (reader.read_audio(dataset_dir, recording) for recording in recordings)
    transcribe = functools.partial(transcriber.transcribe, language=language)

    return speech_accuracy.transcribe_recordings(
        speech_timing.timed_transcribe(transcribe), audio, total=len(recordings)
    )


def evaluate(
    name: str, recordings: list[Recording], available: int, transcripts: list[str], inference_seconds: float
) -> dict[str, Any]:
    reader, language = DATASETS[name]
    references = [recording.transcription for recording in recordings]

    return {
        "metrics": speech_error_rates.error_rates(references, transcripts, language),
        "split": reader.SPLIT,
        "evaluated_samples": len(recordings),
        "available_samples": available,
        "details": {"language": language, "inference_seconds": round(inference_seconds, 1)},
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
        model_package(
            "nemotron_3_5_asr_streaming_0_6b_320ms", {"model": mpk}, {"model": runtime_dir}
        ) as model_package_dir,
        Nemotron_3_5_AsrStreaming_0_6b_320ms(model_package_dir) as transcriber,
    ):
        for name, (recordings, available) in samples.items():
            transcripts, inference_seconds = predict(transcriber, name, args.datasets[name], recordings)
            results[name] = evaluate(name, recordings, available, transcripts, inference_seconds)

    save_report(args.output, results)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
