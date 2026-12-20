r"""Measure how fast Nemotron 3.5 ASR Streaming transcribes FLEURS English test speech on a DevKit.

model_inputs.fleurs selects the first test recordings that hold 30 s of speech, and model_report.speech_performance
times them: RTFx, the seconds of audio transcribed per second, and the latency of one chunk with the share of its
features, encoder call and decoding. inference.py runs the encoder as a streaming Graph. Core records no execution plan
for that route and its Model.benchmark cannot run this encoder, so the report says so in place of the plan and the MLA
stats.

Set up the DevKit shell as in step 7 of docs/getting-started.md, with requirements-performance.txt installed.
Run from /media/nvme/neat-tests/nemotron_3_5_asr_streaming_0_6b_320ms.

    build=build/nemotron_3_5_asr_streaming_0_6b_320ms/w8a16
    ~/pyneat/bin/python models/nemotron_3_5_asr_streaming_0_6b_320ms/scripts/performance.py \
        --mpk $build/model/nemotron_3_5_asr_streaming_0_6b_320ms_w8a16_mpk.tar.gz \
        --dataset fleurs-en-us-test=/media/nvme/datasets/fleurs-en-us-test \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json and the per-recording timings in
asr-timings.json beside it.
"""

# Copied from models/nemotron_3_5_asr_streaming_0_6b_80ms/scripts/performance.py

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

import model_report
import numpy as np
from inference import Nemotron_3_5_AsrStreaming_0_6b_320ms
from model_inputs import fleurs
from model_inputs.package import model_package, runtime_directory
from model_report import speech_performance, speech_timing

DATASET = "fleurs-en-us-test"
# The prompt each recording starts with, as in accuracy.py.
PROMPT_LANGUAGE = Nemotron_3_5_AsrStreaming_0_6b_320ms.DEFAULT_LANGUAGE
# A Model's plan describes the route Model.build takes, with float32 cast stages this benchmark never runs, and
# Core exports no plan for the hand-built Graph that does run.
EXECUTION_PLAN_UNAVAILABLE = "Core cannot export a Model execution plan for this inference-only Graph route"
# Core profiles MLA layers and stages through Model.benchmark. That route fails for this encoder with
# "tensor-set envelope exceeds GStreamer's memory-slot limit", because its tensor set holds the cache tensors.
MLA_STATS_UNAVAILABLE = "unavailable: Model.benchmark cannot carry this encoder's cache tensors"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", required=True, help="compiled model archive")
    parser.add_argument("--resources", type=Path, help="package resources; defaults to the encoder's directory")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=extracted-dataset")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args(argv)

    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not separator:
        parser.error(f"--dataset must be {DATASET}=directory")

    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset_dir: Path) -> tuple[list[fleurs.Recording], list[np.ndarray]]:
    """The measured recordings and their audio, read before timing starts."""
    recordings = fleurs.performance_recordings(dataset_dir)
    audio = [fleurs.read_audio(dataset_dir, recording) for recording in recordings]

    return recordings, audio


def benchmark(
    transcriber: Nemotron_3_5_AsrStreaming_0_6b_320ms, recordings: list[fleurs.Recording], audio: list[np.ndarray]
) -> model_report.Report:
    """Time the recordings one at a time, each from fresh encoder states, and build the report."""
    transcribe = functools.partial(transcriber.transcribe, language=PROMPT_LANGUAGE)
    measured = speech_performance.measure_transcription(
        speech_timing.timed_transcribe(transcribe),
        audio,
        sample_rate=fleurs.SAMPLE_RATE,
    )

    report = speech_performance.report(
        measured,
        {"model": speech_performance.ModelWithoutExecutionPlan(EXECUTION_PLAN_UNAVAILABLE)},
        recordings=[recording.filename for recording in recordings],
        pipeline=pipeline_description(transcriber.config),
        mla_layer_stats={"model": {"status": MLA_STATS_UNAVAILABLE, "layers": []}},
        mla_stage_stats={"model": {"status": MLA_STATS_UNAVAILABLE, "stages": []}},
    )

    # Save the encoder run before close() releases it.
    report.evidence["encoder-run.json"] = json.loads(transcriber.run.json())

    return report


def pipeline_description(config: dict) -> str:
    """What the package runs on each recording, with the chunk runtime_config.json gives."""
    return (
        f"The first {DATASET} recordings in filename order through the log-mel frontend, the BF16 encoder in "
        f"{config['chunk_ms']} ms cached chunks with the {PROMPT_LANGUAGE} language prompt, and the INT8 "
        "predictor and joiner on the CPU."
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    mpk = Path(args.mpk).resolve(strict=True)
    runtime_dir = runtime_directory(
        mpk, args.resources, component="model", folder="model", marker="runtime_config.json"
    )

    recordings, audio = load_inputs(args.dataset_dir)

    with (
        model_package(
            "nemotron_3_5_asr_streaming_0_6b_320ms", {"model": mpk}, {"model": runtime_dir}
        ) as model_package_dir,
        Nemotron_3_5_AsrStreaming_0_6b_320ms(model_package_dir) as transcriber,
    ):
        report = benchmark(transcriber, recordings, audio)

    report.save(args.output)
    print(json.dumps(report.document["metrics"], indent=2))


if __name__ == "__main__":
    main()
