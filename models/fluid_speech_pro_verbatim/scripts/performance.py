"""Benchmark Fluid Speech Pro Verbatim transcription speed and encoder MLA stats on FLEURS English test on a DevKit.

See docs/getting-started.md for DevKit setup and commands.
"""

from __future__ import annotations

import json
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import FluidSpeechProVerbatim
from model_inputs import fleurs
from model_inputs.package import model_package, runtime_directory
from model_report import speech_performance, speech_timing
from model_report.performance import parse_performance_args

DATASET = "fleurs-en-us-test"


def load_inputs(dataset_dir: Path) -> tuple[list[fleurs.Recording], list[np.ndarray]]:
    recordings = fleurs.performance_recordings(dataset_dir)
    audio = [fleurs.read_audio(dataset_dir, recording) for recording in recordings]

    return recordings, audio


def measure_mla_stats(transcriber: FluidSpeechProVerbatim, audio: np.ndarray) -> tuple[dict, dict]:
    options = pyneat.BenchmarkOptions()
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = transcriber.encoder_tensors(next(transcriber.audio_windows(audio)))
    report = transcriber.model.benchmark(options)

    layer_stats, stage_stats = report.mla_layer_stats, report.mla_stage_stats
    layers = [
        {"stage_index": layer.stage_index, "name": layer.name, "latency_us": layer.latency_us}
        for layer in layer_stats.layers
    ]
    stages = [{"stage_index": stage.stage_index, "latency_us": stage.latency_us} for stage in stage_stats.stages]

    return {"status": layer_stats.status, "layers": layers}, {"status": stage_stats.status, "stages": stages}


def benchmark(
    transcriber: FluidSpeechProVerbatim, recordings: list[fleurs.Recording], audio: list[np.ndarray]
) -> model_report.Report:
    measured = speech_performance.measure_transcription(
        speech_timing.timed_transcribe(transcriber.transcribe),
        audio,
        sample_rate=fleurs.SAMPLE_RATE,
    )

    # Core builds its own runners and needs an idle MLA for the stats. The configured Model stays usable.
    transcriber.close()
    layer_stats, stage_stats = measure_mla_stats(transcriber, audio[0])

    return speech_performance.report(
        measured,
        {"model": transcriber.model},
        recordings=[recording.filename for recording in recordings],
        pipeline=pipeline_description(transcriber.config),
        mla_layer_stats={"model": layer_stats},
        mla_stage_stats={"model": stage_stats},
    )


def pipeline_description(config: dict) -> str:
    left, chunk, right = (config[f"{part}_seconds"] for part in ("left", "chunk", "right"))
    return (
        f"The first {DATASET} recordings in filename order through the log-mel frontend, the encoder through the "
        f"Model API in {left + chunk + right} s windows ({left} s past + {chunk} s new + {right} s lookahead), "
        "and the INT8 predictor and joiner on the CPU, timed with the padding masks, the tensor copies and the text "
        "decoding. Not timed: reading the WAV files into memory on the CPU."
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    if args.dataset_id != DATASET:
        raise SystemExit(f"--dataset must be {DATASET}=<directory>")

    mpk = args.mpk.resolve(strict=True)
    runtime_dir = runtime_directory(
        mpk, args.resources, component="model", folder="model", marker="runtime_config.json"
    )

    recordings, audio = load_inputs(args.dataset_dir)

    with (
        model_package("fluid_speech_pro_verbatim", {"model": mpk}, {"model": runtime_dir}) as model_package_dir,
        FluidSpeechProVerbatim(model_package_dir) as transcriber,
    ):
        report = benchmark(transcriber, recordings, audio)

    report.save(args.output)
    print(json.dumps(report.document["metrics"], indent=2))


if __name__ == "__main__":
    main()
