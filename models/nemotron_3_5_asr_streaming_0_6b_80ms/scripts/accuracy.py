r"""Measure Nemotron 3.5 ASR Streaming's word and character error rates on FLEURS English test with its MPK on a
Modalix board.

Run from /media/nvme/neat-tests/nemotron_3_5_asr_streaming_0_6b_80ms on a DevKit set up as in step 8 of
docs/getting-started.md.

    build=build/nemotron_3_5_asr_streaming_0_6b_80ms/w8a16
    ~/pyneat/bin/python models/nemotron_3_5_asr_streaming_0_6b_80ms/scripts/accuracy.py \
        --mpk model=$build/model/nemotron_3_5_asr_streaming_0_6b_80ms_w8a16_mpk.tar.gz \
        --dataset fleurs-en-us-test=/media/nvme/datasets/fleurs-en-us-test \
        --limit 200 \
        --output results/accuracy

It writes results/accuracy/model-report.json. --limit 200 is the dataset's samples in model.yaml, which CI passes.

Each recording of the test split is transcribed in filename order with the en-US prompt, from fresh encoder states, and
scored against FLEURS's raw transcriptions with model_report.speech_error_rates: word and character error rates with the
shared English normalization, and the word error rate as written.
"""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

import model_report
from inference import Nemotron_3_5_AsrStreaming_0_6b_80ms
from model_inputs import fleurs
from model_inputs.package import model_package, runtime_directory
from model_report import speech_accuracy, speech_error_rates, speech_timing

DATASET = "fleurs-en-us-test"
# The prompt each FLEURS en-US recording starts with, one of processor_config.json's prompt_dictionary.
PROMPT_LANGUAGE = Nemotron_3_5_AsrStreaming_0_6b_80ms.DEFAULT_LANGUAGE
# The language of the references, which the shared normalization needs.
TRANSCRIPT_LANGUAGE = "en"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--resources", type=Path, help="the build's output folder; defaults to the MPK's folder")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="measure a seeded sample of recordings")
    args = parser.parse_args(argv)

    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not separator:
        parser.error(f"--dataset must be {DATASET}=<extracted directory>")

    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str]) -> Path:
    if len(values) != 1 or not values[0].startswith("model=") or values[0] == "model=":
        raise SystemExit("--mpk must name exactly model=<path>")

    return Path(values[0].removeprefix("model="))


def load_dataset(dataset_dir: Path, limit: int | None) -> tuple[list[fleurs.Recording], int]:
    """The seeded sample of test recordings to score, and how many the split holds."""
    available = fleurs.recordings(dataset_dir)
    recordings = fleurs.sample(available, limit)

    return recordings, len(available)


def predict(
    transcriber: Nemotron_3_5_AsrStreaming_0_6b_80ms, dataset_dir: Path, recordings: list[fleurs.Recording]
) -> tuple[list[str], float]:
    """Transcribe the recordings one at a time, in order, each from fresh encoder states."""
    audio = (fleurs.read_audio(dataset_dir, recording) for recording in recordings)
    transcribe = functools.partial(transcriber.transcribe, language=PROMPT_LANGUAGE)

    return speech_accuracy.transcribe_recordings(
        speech_timing.timed_transcribe(transcribe), audio, total=len(recordings)
    )


def evaluate(recordings: list[fleurs.Recording], transcripts: list[str]) -> dict[str, float]:
    """Word and character error rates against FLEURS's raw transcriptions, with the shared English normalization."""
    references = [recording.transcription for recording in recordings]
    return speech_error_rates.error_rates(references, transcripts, TRANSCRIPT_LANGUAGE)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpk = parse_mpks(args.mpk).resolve(strict=True)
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

    report = model_report.from_accuracy(
        {
            DATASET: {
                "metrics": metrics,
                "split": fleurs.SPLIT,
                "evaluated_samples": len(recordings),
                "available_samples": available,
                "details": {"language": PROMPT_LANGUAGE, "inference_seconds": round(inference_seconds, 1)},
            },
        }
    )
    report.save(args.output)

    measured = report.document["datasets"][DATASET]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
