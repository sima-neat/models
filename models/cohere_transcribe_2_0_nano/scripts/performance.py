"""Measure Cohere Transcribe 2.0 Nano transcription speed and encoder MLA statistics on a DevKit.
See docs/getting-started.md for setup and commands.
"""

# Adapted from models/parakeet_tdt_0_6b_v3/scripts/performance.py.

from __future__ import annotations

import functools
import json
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import CohereTranscribe_2_0_Nano
from model_inputs import fleurs
from model_inputs.package import model_package, runtime_directory
from model_report import speech_performance, speech_timing
from model_report.performance import parse_performance_args

DATASET = "fleurs-en-us-test"
TRANSCRIPT_LANGUAGE = "en"
# Time ten filled clips so latency percentiles cover more than a few requests.
CLIP_COUNT = 10


def load_inputs(dataset_dir: Path, clip_seconds: float) -> tuple[list[list[fleurs.Recording]], list[np.ndarray]]:
    # Short requests mostly time encoder padding. Join whole recordings in filename order up to the clip limit.
    clips = fleurs.window_clips(dataset_dir, clip_seconds, CLIP_COUNT)
    audio = [np.concatenate([fleurs.read_audio(dataset_dir, recording) for recording in clip]) for clip in clips]

    return clips, audio


def measure_mla_stats(transcriber: CohereTranscribe_2_0_Nano, audio: np.ndarray) -> tuple[dict, dict]:
    options = pyneat.BenchmarkOptions()
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = transcriber.encoder_tensors(audio)
    report = transcriber.model.benchmark(options)

    layer_stats, stage_stats = report.mla_layer_stats, report.mla_stage_stats
    layers = [
        {"stage_index": layer.stage_index, "name": layer.name, "latency_us": layer.latency_us}
        for layer in layer_stats.layers
    ]
    stages = [{"stage_index": stage.stage_index, "latency_us": stage.latency_us} for stage in stage_stats.stages]

    return {"status": layer_stats.status, "layers": layers}, {"status": stage_stats.status, "stages": stages}


def benchmark(
    transcriber: CohereTranscribe_2_0_Nano, clips: list[list[fleurs.Recording]], audio: list[np.ndarray]
) -> model_report.Report:
    transcribe = functools.partial(transcriber.transcribe, language=TRANSCRIPT_LANGUAGE)
    measured = speech_performance.measure_transcription(
        speech_timing.timed_transcribe(transcribe),
        audio,
        sample_rate=fleurs.SAMPLE_RATE,
        # Each clip starts a fresh decoder, so the first step does the same work as the others.
        first_step_includes_setup=False,
    )

    # Core builds its own runners and needs an idle MLA for the stats. The configured Model stays usable.
    transcriber.close()
    layer_stats, stage_stats = measure_mla_stats(transcriber, audio[0])

    return speech_performance.report(
        measured,
        {"model": transcriber.model},
        recordings=["+".join(recording.filename for recording in clip) for clip in clips],
        pipeline=(
            f"{CLIP_COUNT} requests, each joining consecutive {DATASET} recordings in filename order up to "
            f"{transcriber.clip_seconds:g} s. Timed from log-mel features and padding through the encoder, "
            f"INT8 decoder on the CPU with the {TRANSCRIPT_LANGUAGE} prompt and transcript generation. "
            "Not timed: reading and joining the WAV files or profiling the encoder."
        ),
        mla_layer_stats={"model": layer_stats},
        mla_stage_stats={"model": stage_stats},
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    if args.dataset_id != DATASET:
        raise SystemExit(f"--dataset must be {DATASET}=<directory>")

    mpk = args.mpk.resolve(strict=True)
    runtime_dir = runtime_directory(
        mpk, args.resources, component="model", folder="model", marker="runtime_config.json"
    )

    with (
        model_package("cohere_transcribe_2_0_nano", {"model": mpk}, {"model": runtime_dir}) as model_package_dir,
        CohereTranscribe_2_0_Nano(model_package_dir) as transcriber,
    ):
        clips, audio = load_inputs(args.dataset_dir, transcriber.clip_seconds)
        report = benchmark(transcriber, clips, audio)

    report.save(args.output)
    print(json.dumps(report.document["metrics"], indent=2))


if __name__ == "__main__":
    main()
