"""Measure how fast the Parakeet TDT 0.6B v3 package transcribes FLEURS English test speech on a DevKit.

Usage: PYTHONPATH=tools python performance.py --mpk model=<encoder archive> \
    --dataset fleurs-en-us-test=<extracted dataset> --output <directory>

model_inputs.fleurs selects the recordings, the first of the test split that hold 30 s of speech, and
model_report.speech_performance times them and writes the report, as for every speech model: latency for one
pass over the recordings, passes per second, and RTFx, the seconds of audio transcribed per second.

Each recording runs through benchmark_runtime.py, which accuracy.py shares: the log-mel frontend, one encoder
call per window through the Model API, and the INT8 predictor and joiner on the CPU. Core's MLA layer and stage
stats come from a separate Model.benchmark run on Core's own inputs. Neither module is shipped in the model
download.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark_runtime import Transcriber, runtime_directory
from model_inputs import fleurs
from model_report import speech_performance

DATASET = "fleurs-en-us-test"


def measure_mla_stats(mpk):
    """Core's MLA layer and stage stats for one MPK, in the shape Core saves them. Their throughput is not the
    model's, so Core's default run serves."""
    import pyneat

    options = pyneat.BenchmarkOptions()
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    report = pyneat.Model(str(mpk)).benchmark(options)
    layer_stats, stage_stats = report.mla_layer_stats, report.mla_stage_stats
    layers = [
        {"stage_index": layer.stage_index, "name": layer.name, "latency_us": layer.latency_us}
        for layer in layer_stats.layers
    ]
    stages = [{"stage_index": stage.stage_index, "latency_us": stage.latency_us} for stage in stage_stats.stages]
    return {"status": layer_stats.status, "layers": layers}, {"status": stage_stats.status, "stages": stages}


def pipeline_description(config):
    """What the package runs on each recording, with the window runtime_config.json gives."""
    left, chunk, right = (config[f"{part}_seconds"] for part in ("left", "chunk", "right"))
    return (
        f"The first {DATASET} recordings in filename order through the log-mel frontend, the encoder through the "
        f"Model API in {left + chunk + right} s windows ({left} s past + {chunk} s new + {right} s lookahead), "
        "and the INT8 predictor and joiner on the CPU."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", required=True, help="model=<encoder archive>")
    parser.add_argument("--resources", type=Path, help="package resources; the runtime files sit beside the archive")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted dataset>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args()
    mpk = Path(args.mpk.removeprefix("model=")).resolve(strict=True)
    package = runtime_directory(mpk, args.resources.resolve(strict=True) if args.resources else None)
    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not separator:
        parser.error(f"--dataset must be {DATASET}=<directory>")
    dataset = Path(dataset_dir)

    recordings = fleurs.performance_recordings(dataset)
    audio = [fleurs.read_audio(dataset, recording) for recording in recordings]
    layer_stats, stage_stats = measure_mla_stats(mpk)
    with Transcriber(mpk, package) as transcriber:
        measured = speech_performance.measure_transcription(
            transcriber.transcribe, audio, sample_rate=fleurs.SAMPLE_RATE
        )
        report = speech_performance.report(
            measured,
            {"model": transcriber.model},
            recordings=[recording.filename for recording in recordings],
            pipeline=pipeline_description(transcriber.config),
            mla_layer_stats={"model": layer_stats},
            mla_stage_stats={"model": stage_stats},
        )
    report.save(args.output)
    print(json.dumps(report.document["metrics"], indent=2))


if __name__ == "__main__":
    main()
