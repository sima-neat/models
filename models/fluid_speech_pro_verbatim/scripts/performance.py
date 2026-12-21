r"""Measure how fast the Fluid Speech Pro Verbatim package transcribes FLEURS English test speech on a DevKit.

model_inputs.fleurs selects the first test recordings that hold 30 s of speech, and model_report.speech_performance
times them: RTFx, the seconds of audio transcribed per second, and the latency of one window with the share of its
features, encoder call and decoding. A window is timed from its samples in memory to the text so far, with all its CPU
work: the log-mel features, the padding masks, copying the tensors, the token decoding and the text. Reading the WAV
files, loading the package and the warm-up passes are not timed.

Core's MLA layer and stage stats come from a separate Model.benchmark run after the timing. It runs the transcriber's
own encoder Model on the first recording's first window. Its latency and throughput cover the encoder alone, so the
report leaves them out.

Set up the DevKit shell as in step 7 of docs/getting-started.md, with requirements-performance.txt installed.
Run from /media/nvme/neat-tests/fluid_speech_pro_verbatim.

    ~/pyneat/bin/python models/fluid_speech_pro_verbatim/scripts/performance.py \
        --mpk build/fluid_speech_pro_verbatim/w8a16/model/fluid_speech_pro_verbatim_w8a16_mpk.tar.gz \
        --dataset fleurs-en-us-test=/media/nvme/datasets/fleurs-en-us-test \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json and the per-recording timings in
asr-timings.json beside it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import FluidSpeechProVerbatim
from model_inputs import fleurs
from model_inputs.package import model_package, runtime_directory
from model_report import speech_performance, speech_timing

DATASET = "fleurs-en-us-test"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", required=True, help="compiled model archive")
    parser.add_argument("--resources", type=Path, help="package resources; the runtime files sit beside the archive")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted dataset>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args(argv)

    dataset_id, separator, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not separator:
        parser.error(f"--dataset must be {DATASET}=<directory>")

    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset_dir: Path) -> tuple[list[fleurs.Recording], list[np.ndarray]]:
    """The measured recordings and their audio, read before timing starts."""
    recordings = fleurs.performance_recordings(dataset_dir)
    audio = [fleurs.read_audio(dataset_dir, recording) for recording in recordings]

    return recordings, audio


def measure_mla_stats(transcriber: FluidSpeechProVerbatim, audio: np.ndarray) -> tuple[dict, dict]:
    """Core's MLA layer and stage stats for the transcriber's encoder on the recording's first window, in the shape Core
    saves them. Only these stats are kept, so Core's default sample count and duration serve."""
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
    """Time the recordings one at a time, each with a fresh decoder, then collect the MLA stats and build the report."""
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
    """What the package runs on each recording, with the window runtime_config.json gives, and what is not timed."""
    left, chunk, right = (config[f"{part}_seconds"] for part in ("left", "chunk", "right"))
    return (
        f"The first {DATASET} recordings in filename order through the log-mel frontend, the encoder through the "
        f"Model API in {left + chunk + right} s windows ({left} s past + {chunk} s new + {right} s lookahead), "
        "and the INT8 predictor and joiner on the CPU, timed with the padding masks, the tensor copies and the text "
        "decoding. Not timed: reading the WAV files into memory on the CPU."
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    mpk = Path(args.mpk).resolve(strict=True)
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
