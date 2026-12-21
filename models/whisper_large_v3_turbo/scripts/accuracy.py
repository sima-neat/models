"""Score the Whisper Large v3 Turbo deployment's transcripts of FLEURS English and Japanese test and LibriSpeech
test-other.

Usage: PYTHONPATH=tools python accuracy.py --deployment <deployment folder> \
    --dataset fleurs-en-us-test=<extracted dataset> --dataset librispeech-val=<extracted dataset> \
    --dataset fleurs-ja-jp-test=<extracted dataset> \
    --output <directory> [--limit 2000]

Transcribes each recording of a split on its own, in filename order, and scores the transcripts against the
dataset's own transcriptions, as every speech model does: model_inputs.fleurs and model_inputs.librispeech read the
recordings, model_report.speech_accuracy runs them, and model_report.speech_error_rates gives the word and character
error rates after the shared English normalization and the word error rate as written, and for Japanese, which is
written without spaces, the character error rate alone. A recording longer than the
deployment's window is left out and counted in the dataset's details, because the server would drop its audio past
the window. --limit caps each dataset at a seeded sample, and a dataset with fewer recordings is scored whole.

Transcriber runs the model: model_inputs.genai_transcription sends each recording to Neat's GenAI server as one
PCM16 WAV upload, and the server detects the language. A recording the model gives no text for is scored as errors
against its reference. performance.py runs the model with the same code, and tests/test_speech_models.py fails when
the two differ.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import model_report
import numpy as np
from model_inputs import fleurs, genai_transcription, librispeech, subset
from model_report import speech_accuracy, speech_error_rates
from model_report.speech_transcript import StageClock, Step

# The reader of each dataset model.yaml declares, by the dataset's name. FLEURS Japanese has the FLEURS layout.
DATASETS: dict[str, ModuleType] = {
    "fleurs-en-us-test": fleurs,
    "librispeech-val": librispeech,
    "fleurs-ja-jp-test": fleurs,
}
# The language of each dataset's references, which the shared normalization and the choice of metrics need.
TRANSCRIPT_LANGUAGES = {"fleurs-en-us-test": "en", "librispeech-val": "en", "fleurs-ja-jp-test": "ja"}

# From here to Transcriber, the code that runs the model is the same as in performance.py.

# The server detects the language each recording is spoken in.
SPOKEN_LANGUAGE = "auto"


class Transcriber:
    """Neat's GenAI server with the deployment loaded. Call transcribe() for each recording."""

    def __init__(self, deployment: Path) -> None:
        # The server pads or cuts each request to the window of the deployment's audio features, so it drops a
        # recording's audio past the window.
        features = json.loads((deployment / "devkit" / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.window_seconds = features["n_samples"] / features["sampling_rate"]
        self.server = genai_transcription.TranscriptionServer(deployment)

    def close(self) -> None:
        self.server.close()

    def __enter__(self) -> Transcriber:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def transcribe(self, audio: np.ndarray) -> Iterator[Step]:
        """Yield one Step: the recording's transcript and the seconds from its upload to the whole response.

        The server takes a recording in one request and runs the log-mel features, the encoder and the decoder
        inside it, so the step is the whole recording and its stages cannot be timed apart.

        Raises:
            ValueError: the recording is longer than the window, so its transcript would miss the rest.
        """
        if len(audio) > self.window_seconds * fleurs.SAMPLE_RATE:
            raise ValueError(
                f"a recording of {len(audio) / fleurs.SAMPLE_RATE:.1f} s is longer than the "
                f"{self.window_seconds:g} s window the server transcribes, which drops the rest"
            )
        clock = StageClock()
        text = self.server.transcribe(audio, fleurs.SAMPLE_RATE, SPOKEN_LANGUAGE)
        yield clock.step_without_stages(text)


def parse_datasets(values: list[str], parser: argparse.ArgumentParser) -> dict[str, Path]:
    """Each --dataset as <name>=<directory>, for the names model.yaml declares, each at most once."""
    datasets: dict[str, Path] = {}
    for value in values:
        name, separator, directory = value.partition("=")
        if name not in DATASETS or not separator:
            parser.error(f"--dataset must be <name>=<directory> with a name among {', '.join(DATASETS)}, not {value!r}")
        if name in datasets:
            parser.error(f"--dataset names {name} twice")
        datasets[name] = Path(directory)
    return datasets


def score(
    transcriber: Any, name: str, dataset: Path, limit: int | None
) -> tuple[dict[str, Any], list[tuple[Any, str]]]:
    """One dataset's report entry, and each scored recording with its transcript.

    `transcriber` is a Transcriber, or baseline_accuracy.py's FP32Transcriber with the same window and
    transcribe().
    """
    reader = DATASETS[name]
    available = reader.recordings(dataset)
    # --limit caps each dataset, and one with fewer recordings is scored whole, so FLEURS stays whole beside a
    # capped LibriSpeech.
    recordings = subset.sample(available, None if limit is None else min(limit, len(available)))
    # The server drops a recording's audio past the window, so a longer recording is left out and counted.
    window_samples = transcriber.window_seconds * reader.SAMPLE_RATE
    scored = [recording for recording in recordings if recording.sample_count <= window_samples]
    audio = (reader.read_audio(dataset, recording) for recording in scored)
    transcripts, inference_seconds = speech_accuracy.transcribe_recordings(
        transcriber.transcribe, audio, total=len(scored)
    )
    references = [recording.transcription for recording in scored]
    entry = {
        "metrics": speech_error_rates.error_rates(references, transcripts, TRANSCRIPT_LANGUAGES[name]),
        "split": reader.SPLIT,
        "evaluated_samples": len(scored),
        "available_samples": len(available),
        "details": {
            "inference_seconds": round(inference_seconds, 1),
            "longer_than_window": len(recordings) - len(scored),
        },
    }
    return entry, list(zip(scored, transcripts, strict=True))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True, help="the build's deployment folder")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=DIRECTORY",
        help=f"one per dataset to score, among {', '.join(DATASETS)}",
    )
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many recordings of each dataset")
    args = parser.parse_args(argv)
    datasets = parse_datasets(args.dataset, parser)
    if args.limit is not None and args.limit < 1:
        # Before the model loads, where subset.sample would raise after it.
        parser.error("--limit must be at least 1")

    with Transcriber(args.deployment.resolve(strict=True)) as transcriber:
        results = {name: score(transcriber, name, dataset, args.limit)[0] for name, dataset in datasets.items()}
    report = model_report.from_accuracy(results)
    report.save(args.output)
    measured = report.document["datasets"]
    print(
        json.dumps(
            {
                name: {metric: round(value, 4) for metric, value in result["metrics"].items()}
                for name, result in measured.items()
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
