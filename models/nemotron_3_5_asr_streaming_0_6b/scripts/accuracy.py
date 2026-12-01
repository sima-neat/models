"""Measure Nemotron 3.5 ASR Streaming's word and character error rates on FLEURS English test with its MPK on a
Modalix board.

Usage: PYTHONPATH=tools python accuracy.py --mpk model=encoder_mpk.tar.gz --resources package \
    --dataset fleurs-en-us-test=extracted-dataset --output results [--limit 20]

Transcribes the recordings of test.tsv in filename order with the en-US prompt, each from fresh encoder states,
and scores the transcripts against FLEURS's raw transcriptions with model_report.speech: word and character error
rates with the shared English normalization, and the word error rate as written.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import model_report
from benchmark_runtime import Transcriber, read_audio, runtime_directory
from model_report import log
from model_report.speech import char_error_rate, word_error_rate, word_error_rate_as_written

DATASET = "fleurs-en-us-test"
SPLIT = "test"
LANGUAGE = "en-US"
# Columns of a FLEURS test.tsv row.
FILE_NAME, RAW_TRANSCRIPTION, SAMPLE_COUNT = 1, 2, 5
COLUMNS = 7
PROGRESS_EVERY = 50


def recordings(directory):
    """The rows of test.tsv in filename order."""
    rows = [line.split("\t") for line in (directory / "test.tsv").read_text(encoding="utf-8").splitlines()]
    if not rows or any(len(row) != COLUMNS for row in rows):
        raise ValueError(f"expected the original {COLUMNS}-column FLEURS test.tsv in {directory}")
    if any(Path(row[FILE_NAME]).name != row[FILE_NAME] or not row[FILE_NAME].endswith(".wav") for row in rows):
        raise ValueError(f"expected WAV file names without folders in {directory / 'test.tsv'}")
    return sorted(rows, key=lambda row: row[FILE_NAME])


def sample(rows, limit):
    """Every row, or a seeded sample of limit rows, in filename order."""
    return sorted(random.Random(0).sample(rows, limit), key=lambda row: row[FILE_NAME]) if limit else rows


def transcribe(transcriber, audio):
    text = ""
    for text in transcriber.transcribe(audio, LANGUAGE):
        pass
    return text


def transcribe_recordings(transcriber, directory, rows):
    """Each row's raw transcription and the model's transcript of its recording."""
    references, transcripts = [], []
    started = time.monotonic()
    for count, row in enumerate(rows, start=1):
        audio = read_audio(directory / "audio" / SPLIT / row[FILE_NAME])
        if len(audio) != int(row[SAMPLE_COUNT]):
            raise ValueError(f"FLEURS sample count differs from the TSV: {row[FILE_NAME]}")
        references.append(row[RAW_TRANSCRIPTION])
        transcripts.append(transcribe(transcriber, audio))
        if count == 1 or count % PROGRESS_EVERY == 0 or count == len(rows):
            log(f"{count}/{len(rows)} recordings, {(time.monotonic() - started) / count:.1f} s/recording")
    return references, transcripts


def scores(references, transcripts):
    return {
        "wer": word_error_rate(references, transcripts, "en"),
        "wer_as_written": word_error_rate_as_written(references, transcripts),
        "cer": char_error_rate(references, transcripts, "en"),
    }


def parse_mpks(values: list[str]) -> Path:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(mpks) != len(values) or set(mpks) != {"model"}:
        raise SystemExit("--mpk must name exactly model=<path>")
    return Path(mpks["model"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--resources", type=Path, help="the build's output folder; defaults to the MPK's folder")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="measure a seeded sample of recordings")
    args = parser.parse_args(argv)
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not separator:
        parser.error(f"--dataset must be {DATASET}=<extracted directory>")
    dataset = Path(dataset_dir)
    mpk = parse_mpks(args.mpk).resolve(strict=True)
    package = runtime_directory(mpk, args.resources.resolve(strict=True) if args.resources else None)

    available = recordings(dataset)
    selected = sample(available, args.limit)
    started = time.monotonic()
    with Transcriber(mpk, package) as transcriber:
        references, transcripts = transcribe_recordings(transcriber, dataset, selected)
    inference_seconds = time.monotonic() - started

    report = model_report.from_accuracy(
        {
            dataset_id: {
                "metrics": scores(references, transcripts),
                "split": SPLIT,
                "evaluated_samples": len(selected),
                "available_samples": len(available),
                "details": {"language": LANGUAGE, "inference_seconds": round(inference_seconds, 1)},
            },
        }
    )
    report.save(args.output)
    measured = report.document["datasets"][dataset_id]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
