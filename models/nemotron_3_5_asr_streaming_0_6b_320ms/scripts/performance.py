"""Benchmark Nemotron 3.5 ASR Streaming (320 ms) transcription speed on FLEURS English test on a DevKit.

See docs/getting-started.md for DevKit setup and commands.
"""

# Copied from models/nemotron_3_5_asr_streaming_0_6b_80ms/scripts/performance.py

from __future__ import annotations

import functools
import json
from pathlib import Path

import model_report
import numpy as np
from inference import Nemotron_3_5_AsrStreaming_0_6b_320ms
from model_inputs import fleurs
from model_inputs.package import model_package, runtime_directory
from model_report import speech_performance, speech_timing
from model_report.performance import parse_performance_args

DATASET = "fleurs-en-us-test"
# The prompt each recording starts with, as in accuracy.py.
PROMPT_LANGUAGE = Nemotron_3_5_AsrStreaming_0_6b_320ms.DEFAULT_LANGUAGE
# A Model's plan describes the route Model.build takes, with float32 cast stages this benchmark never runs, and
# Core exports no plan for the hand-built Graph that does run.
EXECUTION_PLAN_UNAVAILABLE = "Core cannot export a Model execution plan for this inference-only Graph route"
# Core profiles MLA layers and stages only through Model.benchmark, which runs the route Model.build takes. That route
# casts float32 inputs, so it does not take the Graph's BF16 tensors. The inputs Core generates for it fail with
# "tensor-set envelope exceeds GStreamer's memory-slot limit": each cache tensor gets its own allocation, and one call
# holds at most 16.
MLA_STATS_UNAVAILABLE = "unavailable: Model.benchmark does not run this encoder's BF16 streaming Graph"


def load_inputs(dataset_dir: Path) -> tuple[list[fleurs.Recording], list[np.ndarray]]:
    recordings = fleurs.performance_recordings(dataset_dir)
    audio = [fleurs.read_audio(dataset_dir, recording) for recording in recordings]

    return recordings, audio


def benchmark(
    transcriber: Nemotron_3_5_AsrStreaming_0_6b_320ms, recordings: list[fleurs.Recording], audio: list[np.ndarray]
) -> model_report.Report:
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
    return (
        f"The first {DATASET} recordings in filename order through the log-mel frontend, the BF16 encoder in "
        f"{config['chunk_ms']} ms cached chunks with the {PROMPT_LANGUAGE} language prompt, and the INT8 "
        "predictor and joiner on the CPU, timed with the masks, the tensor copies, the cache updates and the text "
        "decoding. Not timed: reading the WAV files into memory on the CPU."
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    if args.dataset_id != DATASET:
        raise SystemExit(f"--dataset must be {DATASET}=directory")

    mpk = args.mpk.resolve(strict=True)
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
