"""Score Nemotron 3.5 ASR Streaming (80 ms) on FLEURS English test on a DevKit.

See docs/getting-started.md for DevKit setup. Transcribes recordings in filename order with the en-US prompt from fresh
encoder states and reports normalized English WER/CER and raw WER via model_report.speech_error_rates.
"""

from __future__ import annotations

import functools
from pathlib import Path

from inference import Nemotron_3_5_AsrStreaming_0_6b_80ms
from model_inputs import fleurs
from model_inputs.package import model_package, runtime_directory
from model_report import speech_accuracy, speech_error_rates, speech_timing
from model_report.accuracy import parse_accuracy_args, parse_mpk, save_accuracy_report

DATASET = "fleurs-en-us-test"
# The prompt each FLEURS en-US recording starts with, one of processor_config.json's prompt_dictionary.
PROMPT_LANGUAGE = Nemotron_3_5_AsrStreaming_0_6b_80ms.DEFAULT_LANGUAGE
# The language of the references, which the shared normalization needs.
TRANSCRIPT_LANGUAGE = "en"


def load_dataset(dataset_dir: Path, limit: int | None) -> tuple[list[fleurs.Recording], int]:
    available = fleurs.recordings(dataset_dir)
    recordings = fleurs.sample(available, limit)

    return recordings, len(available)


def predict(
    transcriber: Nemotron_3_5_AsrStreaming_0_6b_80ms, dataset_dir: Path, recordings: list[fleurs.Recording]
) -> tuple[list[str], float]:
    audio = (fleurs.read_audio(dataset_dir, recording) for recording in recordings)
    transcribe = functools.partial(transcriber.transcribe, language=PROMPT_LANGUAGE)

    return speech_accuracy.transcribe_recordings(
        speech_timing.timed_transcribe(transcribe), audio, total=len(recordings)
    )


def evaluate(recordings: list[fleurs.Recording], transcripts: list[str]) -> dict[str, float]:
    references = [recording.transcription for recording in recordings]
    return speech_error_rates.error_rates(references, transcripts, TRANSCRIPT_LANGUAGE)


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    if args.dataset_id != DATASET:
        raise SystemExit(f"--dataset must be {DATASET}=<extracted directory>")

    mpk = parse_mpk(args.mpk).resolve(strict=True)
    runtime_dir = runtime_directory(
        mpk, args.resources, component="model", folder="model", marker="runtime_config.json"
    )

    recordings, available = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package(
            "nemotron_3_5_asr_streaming_0_6b_80ms", {"model": mpk}, {"model": runtime_dir}
        ) as model_package_dir,
        Nemotron_3_5_AsrStreaming_0_6b_80ms(model_package_dir) as transcriber,
    ):
        transcripts, inference_seconds = predict(transcriber, args.dataset_dir, recordings)

    metrics = evaluate(recordings, transcripts)

    details = {"language": PROMPT_LANGUAGE, "inference_seconds": round(inference_seconds, 1)}
    save_accuracy_report(
        args.output,
        DATASET,
        metrics,
        split=fleurs.SPLIT,
        evaluated_samples=len(recordings),
        available_samples=available,
        details=details,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
