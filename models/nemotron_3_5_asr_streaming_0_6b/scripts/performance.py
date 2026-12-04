"""Measure how fast Nemotron 3.5 ASR Streaming transcribes FLEURS English test speech on a DevKit.

Usage: PYTHONPATH=tools python performance.py --mpk encoder_mpk.tar.gz \
    --dataset fleurs-en-us-test=extracted-dataset --output results

model_inputs.fleurs selects the recordings, the first of the test split that hold 30 s of speech, and
model_report.speech_performance times them and writes the report, as for every speech model: latency for one
pass over the recordings, passes per second, and RTFx, the seconds of audio transcribed per second.

Each recording runs through benchmark_runtime.py, which accuracy.py shares: log-mel extraction, one encoder call
per chunk and the INT8 predictor and joiner on the CPU, with the en-US prompt the accuracy stage uses. Neither
module is shipped in the model download. Core records no execution plan for the runtime's Graph route and its
Model.benchmark cannot run this encoder, so the report says so in place of the plan and of the MLA stats.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark_runtime import Transcriber, runtime_directory
from model_inputs import fleurs
from model_report import speech_performance

DATASET = "fleurs-en-us-test"
PROMPT_LANGUAGE = "en-US"  # same as accuracy.PROMPT_LANGUAGE, so both stages run the model with one prompt
# A Model's plan describes the route Model.build takes, with float32 cast stages this benchmark never runs, and
# Core exports no plan for the hand-built Graph that does run.
EXECUTION_PLAN_UNAVAILABLE = "Core cannot export a Model execution plan for this inference-only Graph route"
# Core profiles MLA layers and stages through Model.benchmark. That route fails for this encoder with
# "tensor-set envelope exceeds GStreamer's memory-slot limit", because its tensor set holds the cache tensors.
MLA_STATS_UNAVAILABLE = "unavailable: Model.benchmark cannot carry this encoder's cache tensors"


def pipeline_description(config):
    """What the package runs on each recording, with the chunk runtime_config.json gives."""
    return (
        f"The first {DATASET} recordings in filename order through the log-mel frontend, the BF16 encoder in "
        f"{config['chunk_ms']} ms cached chunks with the {PROMPT_LANGUAGE} language prompt, and the INT8 "
        "predictor and joiner on the CPU."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", required=True, help="encoder archive, optionally model=path")
    parser.add_argument("--resources", type=Path, help="package resources; defaults to the encoder's directory")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=extracted-dataset")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args()
    mpk = Path(args.mpk.removeprefix("model=")).resolve(strict=True)
    package = runtime_directory(mpk, args.resources.resolve(strict=True) if args.resources else None)
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not separator:
        parser.error(f"--dataset must be {DATASET}=directory")
    dataset = Path(dataset_dir)

    recordings = fleurs.performance_recordings(dataset)
    audio = [fleurs.read_audio(dataset, recording) for recording in recordings]
    with Transcriber(mpk, package, PROMPT_LANGUAGE) as transcriber:
        measured = speech_performance.measure_transcription(
            transcriber.transcribe, audio, sample_rate=fleurs.SAMPLE_RATE
        )
        report = speech_performance.report(
            measured,
            {"model": speech_performance.ModelWithoutExecutionPlan(EXECUTION_PLAN_UNAVAILABLE)},
            recordings=[recording.filename for recording in recordings],
            pipeline=pipeline_description(transcriber.config),
            mla_layer_stats={"model": {"status": MLA_STATS_UNAVAILABLE, "layers": []}},
            mla_stage_stats={"model": {"status": MLA_STATS_UNAVAILABLE, "stages": []}},
        )
        report.evidence["encoder-run.json"] = json.loads(transcriber.run.json())
    report.save(args.output)
    print(json.dumps(report.document["metrics"], indent=2))


if __name__ == "__main__":
    main()
