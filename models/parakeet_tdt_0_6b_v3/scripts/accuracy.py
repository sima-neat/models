"""Score the Parakeet TDT 0.6B v3 package's transcripts of FLEURS English test.

Usage: PYTHONPATH=tools python accuracy.py --mpk model=<encoder archive> --resources <package> \
    --dataset fleurs-en-us-test=<extracted dataset> --output <directory> [--limit 20]

Transcribes each recording of the test split on its own, in filename order, and scores the transcripts against
FLEURS's raw transcriptions, as every speech model does: model_inputs.fleurs reads the recordings,
model_report.speech_accuracy runs them, and model_report.speech_error_rates gives the word and character error
rates after the shared English normalization and the word error rate as written. The model runs through
benchmark_runtime.py, which performance.py shares.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import model_report
from benchmark_runtime import Transcriber, runtime_directory
from model_inputs import fleurs
from model_report import speech_accuracy, speech_error_rates

DATASET = "fleurs-en-us-test"
# The language of the references, which the shared normalization needs. The model itself takes none.
TRANSCRIPT_LANGUAGE = "en"


def parse_mpks(values):
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(mpks) != len(values) or set(mpks) != {"model"}:
        raise SystemExit("--mpk must name exactly model=<path>")
    return Path(mpks["model"])


def main(argv=None) -> int:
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

    report = model_report.from_accuracy({
        dataset_id: {
            "metrics": speech_error_rates.error_rates(references, transcripts, TRANSCRIPT_LANGUAGE),
            "split": fleurs.SPLIT,
            "evaluated_samples": len(recordings),
            "available_samples": len(available),
            "details": {"inference_seconds": round(inference_seconds, 1)},
        },
    })
    report.save(args.output)
    measured = report.document["datasets"][dataset_id]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
