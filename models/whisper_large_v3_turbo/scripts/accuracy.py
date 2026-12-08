"""Score the Whisper Large v3 Turbo deployment's transcripts of FLEURS English test.

Usage: PYTHONPATH=tools python accuracy.py --deployment <deployment folder> \
    --dataset fleurs-en-us-test=<extracted dataset> --output <directory> [--limit 20]

Transcribes each recording of the test split on its own, in filename order, and scores the transcripts against
FLEURS's raw transcriptions, as every speech model does: model_inputs.fleurs reads the recordings,
model_report.speech_accuracy runs them, and model_report.speech_error_rates gives the word and character error
rates after the shared English normalization and the word error rate as written.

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

import model_report
import numpy as np
from model_inputs import fleurs, genai_transcription
from model_report import speech_accuracy, speech_error_rates
from model_report.speech_transcript import StageClock, Step

DATASET = "fleurs-en-us-test"
# The language of the references, which the shared normalization needs.
TRANSCRIPT_LANGUAGE = "en"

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True, help="the build's deployment folder")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of recordings")
    args = parser.parse_args(argv)
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not separator:
        parser.error(f"--dataset must be {DATASET}=<directory>")
    dataset = Path(dataset_dir)

    available = fleurs.recordings(dataset)
    recordings = fleurs.sample(available, args.limit)
    audio = (fleurs.read_audio(dataset, recording) for recording in recordings)
    with Transcriber(args.deployment.resolve(strict=True)) as transcriber:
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
