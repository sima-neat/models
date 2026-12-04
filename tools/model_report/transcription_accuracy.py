"""Score a native speech recognition deployment's FLEURS English test transcripts through Neat's GenAI server.

A model's scripts/accuracy.py calls main(). The runner passes --deployment (the LLiMa deployment folder),
--dataset fleurs-en-us-test=<extracted dataset> and --output, plus --limit to score a seeded sample.

Each recording is transcribed on its own, whole, as its own 16 kHz PCM16 WAV upload to /v1/audio/transcriptions
with automatic language detection, and scored against FLEURS's raw transcription with model_report.speech: the
word and character error rates after the shared English normalization, and the word error rate as written. The
upload and server transport are transcription_benchmark's, which scripts/performance.py shares, so a transcript
is produced the same way it is timed.

Needs only the Python standard library and PyNeat, so it runs in PyNeat's environment on a DevKit.
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from pathlib import Path

import model_report
from model_report import log
from model_report.speech import char_error_rate, word_error_rate, word_error_rate_as_written
from model_report.transcription_benchmark import DATASET, SERVED_NAME, _free_port, _request, read_wav, wav_bytes

SPLIT = "test"
# The language of the references, which the shared normalization needs. The server detects the speech's own.
LANGUAGE = "en"
REQUEST_TIMEOUT_S = 600


def recordings(directory: Path) -> list[list[str]]:
    """test.tsv rows in filename order: id, file name, raw transcription, and four more columns."""
    rows = [line.split("\t") for line in (directory / f"{SPLIT}.tsv").read_text(encoding="utf-8").splitlines()]
    if not rows or any(len(row) != 7 for row in rows):
        raise SystemExit(f"expected the original seven-column FLEURS {SPLIT}.tsv in {directory}")
    if any(Path(row[1]).name != row[1] or not row[1].endswith(".wav") for row in rows):
        raise SystemExit(f"expected FLEURS WAV filenames without a folder in {SPLIT}.tsv")
    return sorted(rows, key=lambda row: row[1])


def sample(rows: list[list[str]], limit: int | None) -> list[list[str]]:
    """Every row, or a seeded sample of limit rows, in filename order."""
    return sorted(random.Random(0).sample(rows, limit), key=lambda row: row[1]) if limit else rows


def transcript(url: str, audio: bytes) -> str:
    """One unstreamed transcription's text.

    Unlike the benchmark's, an empty transcript is returned rather than raised: a recording the model fails to
    transcribe is scored as errors against its reference, which is the accuracy the deployment has.
    """
    with urllib.request.urlopen(_request(url, audio, stream=False), timeout=REQUEST_TIMEOUT_S) as response:
        return json.loads(response.read())["text"]


def scores(references: list[str], transcripts: list[str]) -> dict[str, float]:
    return {
        "wer": word_error_rate(references, transcripts, LANGUAGE),
        "wer_as_written": word_error_rate_as_written(references, transcripts),
        "cer": char_error_rate(references, transcripts, LANGUAGE),
    }


def score_deployment(
    deployment: Path, directory: Path, selected: list[list[str]]
) -> tuple[list[str], list[str], float]:
    """Transcribe each selected recording through its own request, with the server loaded once."""
    import pyneat

    options = pyneat.genai.GenAIServerOptions()
    options.host, options.port = "127.0.0.1", _free_port()
    server = pyneat.genai.GenAIServer(options)
    server.add_model(str(deployment), SERVED_NAME)
    server.start()
    url = f"http://{options.host}:{options.port}"
    references: list[str] = []
    transcripts: list[str] = []
    started = time.monotonic()
    try:
        for count, row in enumerate(selected, start=1):
            audio = read_wav(directory / "audio" / SPLIT / row[1])
            if len(audio) != int(row[5]):
                raise SystemExit(f"FLEURS sample count differs from the TSV: {row[1]}")
            references.append(row[2])
            transcripts.append(transcript(url, wav_bytes(audio)))
            if count == 1 or count % 50 == 0 or count == len(selected):
                seconds = (time.monotonic() - started) / count
                log(f"{count}/{len(selected)} recordings, {seconds:.1f} s/recording")
    finally:
        server.stop()
    return references, transcripts, time.monotonic() - started


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", required=True, type=Path)
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of recordings")
    args = parser.parse_args(argv)
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not separator:
        parser.error(f"--dataset must be {DATASET}=<directory>")
    directory = Path(dataset_dir)

    available = recordings(directory)
    selected = sample(available, args.limit)
    references, transcripts, inference_seconds = score_deployment(
        args.deployment.resolve(strict=True), directory, selected
    )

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
