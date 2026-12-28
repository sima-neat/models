"""Measure how fast Whisper Large v3 Turbo transcribes FLEURS test speech on a DevKit.

See docs/getting-started.md for DevKit setup. Joins consecutive FLEURS recordings into 30 s windows and times 10 clips
through Neat's GenAI server with model_report.speech_performance.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from model_inputs import fleurs, genai_transcription
from model_report import speech_performance
from model_report.speech_transcript import StageClock, Step

DATASETS = ("fleurs-en-us-test", "fleurs-ja-jp-test")
# Enough clips that the latency percentiles rest on more than a few requests.
CLIP_COUNT = 10
# The model runs inside the server, so the script holds no pyneat.Model to export a plan or MLA stats from.
NO_EXECUTION_PLAN = "The model runs inside Neat's GenAI server, which exports no execution plan"
MLA_LAYER_STATS = {"status": "not requested", "layers": []}
MLA_STAGE_STATS = {"status": "not requested", "stages": []}


def pipeline_description(dataset_name: str, window_seconds: float) -> str:
    """The workload's sentence on the clips and what the server runs on each."""
    return (
        f"The first {CLIP_COUNT} clips of consecutive {dataset_name} recordings in filename order, each as many "
        f"recordings as fit in Whisper's {window_seconds:g} s window, as one PCM16 WAV upload to the transcription "
        "endpoint of Neat's GenAI server, which detects the language and runs the log-mel features, the encoder and "
        "the decoder. One step is one whole clip, from its upload to its whole transcript."
    )


# From here to Transcriber, the code that runs the model is the same as in accuracy.py.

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True, help="the build's deployment folder")
    parser.add_argument("--dataset", required=True, help=f"<name>=<extracted dataset>, among {', '.join(DATASETS)}")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args()
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id not in DATASETS or not separator:
        parser.error(f"--dataset must be <name>=<directory> with a name among {', '.join(DATASETS)}")
    dataset = Path(dataset_dir)

    with Transcriber(args.deployment.resolve(strict=True)) as transcriber:
        clips = fleurs.window_clips(dataset, transcriber.window_seconds, CLIP_COUNT)
        audio = [np.concatenate([fleurs.read_audio(dataset, recording) for recording in clip]) for clip in clips]
        # A request sets nothing up in the loaded server, so a clip's only step counts toward the latency.
        measured = speech_performance.measure_transcription(
            transcriber.transcribe, audio, sample_rate=fleurs.SAMPLE_RATE, first_step_includes_setup=False
        )
    report = speech_performance.report(
        measured,
        {"model": speech_performance.ModelWithoutExecutionPlan(NO_EXECUTION_PLAN)},
        recordings=["+".join(recording.filename for recording in clip) for clip in clips],
        pipeline=pipeline_description(dataset_id, transcriber.window_seconds),
        mla_layer_stats={"model": MLA_LAYER_STATS},
        mla_stage_stats={"model": MLA_STAGE_STATS},
    )
    report.save(args.output)
    print(json.dumps(report.document["metrics"], indent=2))


if __name__ == "__main__":
    main()
