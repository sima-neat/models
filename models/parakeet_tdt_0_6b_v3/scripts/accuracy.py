"""Score the Parakeet TDT 0.6B v3 package's transcripts of FLEURS English test.

Usage: PYTHONPATH=tools python accuracy.py --mpk model=<encoder archive> --resources <package> \
    --dataset fleurs-en-us-test=<extracted dataset> --output <directory> [--limit 20]

Transcribes each recording of test.tsv on its own, in filename order, and scores the transcripts against FLEURS's
raw transcriptions with model_report.speech: the word and character error rates after the shared English
normalization, and the word error rate as written. The model runs through benchmark_runtime.py, which
performance.py shares.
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
# The language of the references, which the shared normalization needs. The model itself takes none.
LANGUAGE = "en"


def recordings(directory):
    """test.tsv rows in filename order: id, file name, raw transcription, and four more columns."""
    rows = [line.split("\t") for line in (directory / f"{SPLIT}.tsv").read_text(encoding="utf-8").splitlines()]
    if not rows or any(len(row) != 7 for row in rows):
        raise SystemExit(f"expected the original seven-column FLEURS {SPLIT}.tsv in {directory}")
    if any(Path(row[1]).name != row[1] or not row[1].endswith(".wav") for row in rows):
        raise SystemExit(f"expected FLEURS WAV filenames without a folder in {SPLIT}.tsv")
    return sorted(rows, key=lambda row: row[1])


def sample(rows, limit):
    """Every row, or a seeded sample of limit rows, in filename order."""
    return sorted(random.Random(0).sample(rows, limit), key=lambda row: row[1]) if limit else rows


def transcribe(transcriber, audio):
    text = ""
    for text in transcriber.transcribe(audio):
        pass
    return text


def scores(references, transcripts):
    return {
        "wer": word_error_rate(references, transcripts, LANGUAGE),
        "wer_as_written": word_error_rate_as_written(references, transcripts),
        "cer": char_error_rate(references, transcripts, LANGUAGE),
    }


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
    directory = Path(dataset_dir)
    mpk = parse_mpks(args.mpk).resolve(strict=True)
    package = runtime_directory(mpk, args.resources.resolve(strict=True) if args.resources else None)

    available = recordings(directory)
    selected = sample(available, args.limit)
    references, transcripts = [], []
    started = time.monotonic()
    with Transcriber(mpk, package) as transcriber:
        for count, row in enumerate(selected, start=1):
            audio = read_audio(directory / "audio" / SPLIT / row[1])
            if len(audio) != int(row[5]):
                raise SystemExit(f"FLEURS sample count differs from the TSV: {row[1]}")
            references.append(row[2])
            transcripts.append(transcribe(transcriber, audio))
            if count == 1 or count % 50 == 0 or count == len(selected):
                seconds = (time.monotonic() - started) / count
                log(f"{count}/{len(selected)} recordings, {seconds:.1f} s/recording")
    inference_seconds = time.monotonic() - started

    report = model_report.from_accuracy({
        dataset_id: {
            "metrics": scores(references, transcripts),
            "split": SPLIT,
            "evaluated_samples": len(selected),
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
