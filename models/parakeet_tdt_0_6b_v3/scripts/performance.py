"""Measure how fast the Parakeet TDT 0.6B v3 package transcribes a 30-second recording, and how soon its first
text appears on a live stream.

Usage: PYTHONPATH=tools python performance.py --mpk model=<encoder archive> \
    --dataset fleurs-en-us-test=<extracted dataset> --output <directory>

The recording is 30 s of FLEURS English test speech: the recordings in filename order, joined without silence
and cut at 480,000 samples. --audio takes a local 16 kHz mono WAV of at least 30 s instead.

The unpaced pass transcribes the recording as fast as the package allows: the log-mel frontend, one encoder call
per window through the Model API, and the INT8 predictor and joiner on the CPU. Latency is the time for the whole
recording, throughput is recordings per second, and the real-time factor is processing seconds per second of
audio, with the audio that overlapping windows share counted once. The paced pass replays the recording as a
live stream: each window waits until its last sample, lookahead included, would have arrived. Time to first text
runs from the first audio sample to the first text that is not whitespace, so leading silence counts. Loading,
WAV decoding and warm-up are outside both passes.

Core's MLA layer and stage stats come from a separate Model.benchmark run on Core's own inputs. The model runs
through benchmark_runtime.py, which accuracy.py shares; neither is shipped in the model download.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import model_report
import numpy as np
from benchmark_runtime import SAMPLE_RATE, Transcriber, read_audio, runtime_directory, window_bounds

DATASET = "fleurs-en-us-test"
RECORDING_SECONDS = 30
WARMUP_RECORDINGS = 2
MEASURED_RECORDINGS = 10
MIN_DURATION_S = 60
FIRST_TEXT_TRIALS = 5


def load_audio(path):
    audio = read_audio(path)
    if len(audio) < RECORDING_SECONDS * SAMPLE_RATE:
        raise ValueError(f"use at least {RECORDING_SECONDS} seconds of speech, found {len(audio) / SAMPLE_RATE:.1f}")
    return audio


def load_dataset(directory):
    """The first RECORDING_SECONDS of the dataset's recordings joined in filename order, and which they are."""
    rows = [line.split("\t") for line in (directory / "test.tsv").read_text(encoding="utf-8").splitlines()]
    if not rows or any(len(row) != 7 for row in rows):
        raise ValueError("expected the original seven-column FLEURS test.tsv")
    filenames = [row[1] for row in rows]
    if len(set(filenames)) != len(filenames) or any(
        Path(name).name != name or not name.endswith(".wav") for name in filenames
    ):
        raise ValueError("expected unique FLEURS WAV filenames without a folder")
    pieces, selected, remaining = [], [], RECORDING_SECONDS * SAMPLE_RATE
    for row in sorted(rows, key=lambda row: row[1]):
        path = directory / "audio/test" / row[1]
        audio = read_audio(path)
        if len(audio) != int(row[5]):
            raise ValueError(f"FLEURS sample count differs from the TSV: {row[1]}")
        count = min(remaining, len(audio))
        pieces.append(audio[:count])
        selected.append(
            {
                "id": f"en_us/test/{path.stem}",
                "samples_used": count,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
        remaining -= count
        if not remaining:
            break
    if remaining:
        raise ValueError(f"the FLEURS input holds less than {RECORDING_SECONDS} seconds of audio")
    return np.concatenate(pieces), {"source": DATASET, "recordings": selected}


def mla_stats(mpk):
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


def transcribe_recording(transcriber, audio):
    started = time.perf_counter()
    text = ""
    for text in transcriber.transcribe(audio):
        pass
    elapsed = time.perf_counter() - started
    if not text.strip():
        raise RuntimeError("no visible text: use speech audio and check the runtime before benchmarking")
    return elapsed, text


def time_to_first_text(transcriber, audio):
    """Seconds from the first audio sample to the first visible text, with each window held back until the
    audio it reads would have arrived on a live stream."""
    started = time.perf_counter()
    iterator = transcriber.transcribe(audio)
    try:
        index = 0
        while True:
            *_, window_end = window_bounds(transcriber.config, index, len(audio))
            delay = started + window_end / SAMPLE_RATE - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            try:
                text = next(iterator)
            except StopIteration:
                raise RuntimeError("no visible text in the paced recording") from None
            if text.strip():
                return time.perf_counter() - started
            index += 1
    finally:
        iterator.close()


def benchmark_pipeline(transcriber, audio, input_metadata, stats, output):
    import pyneat

    for _ in range(WARMUP_RECORDINGS):
        transcribe_recording(transcriber, audio)
    monitor = pyneat.TelemetryMonitor()
    seconds = []
    monitor.start()
    started = time.perf_counter()
    try:
        while len(seconds) < MEASURED_RECORDINGS or time.perf_counter() - started < MIN_DURATION_S:
            elapsed, transcript = transcribe_recording(transcriber, audio)
            seconds.append(elapsed)
        span = time.perf_counter() - started
    finally:
        telemetry = monitor.stop()
    # Each call starts a new recording: fresh decoder state, with the Model and its runner still loaded.
    first_text = [time_to_first_text(transcriber, audio) for _ in range(FIRST_TEXT_TRIALS)]

    duration = len(audio) / SAMPLE_RATE
    benchmark = pyneat.BenchmarkReport()
    benchmark.latency_ms = float(np.mean(seconds) * 1000)
    for percentile in (50, 95, 99):
        setattr(benchmark, f"latency_p{percentile}_ms", float(np.percentile(seconds, percentile) * 1000))
    benchmark.fps = len(seconds) / span
    benchmark.throughput_duration_ms = span * 1000
    benchmark.throughput_samples = len(seconds)
    config = transcriber.config
    left, chunk, right = (config[f"{part}_seconds"] for part in ("left", "chunk", "right"))
    digest = hashlib.sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest()
    layer_stats, stage_stats = stats
    report = model_report.from_performance(
        benchmark,
        {"model": transcriber.model},
        workload=(
            f"One {duration:.3f} s 16 kHz mono stream from {input_metadata['source']}, float32 PCM SHA-256 {digest}; "
            f"{left + chunk + right} s windows ({left} s past + {chunk} s new + {right} s lookahead); "
            "the log-mel frontend, the encoder through the Model API and the INT8 predictor and joiner on the "
            "CPU, one recording at a time. Latency is unpaced transcription of the whole recording; throughput "
            "is recordings per second; the real-time factor is unpaced processing seconds per second of audio, "
            f"with overlap counted once. Time to first text is the mean of {FIRST_TEXT_TRIALS} paced replays "
            "from the first audio sample to the first visible text, including input buffering, lookahead and "
            "leading silence. The models stay loaded; WAV decoding and warm-up are excluded"
        ),
        telemetry=telemetry,
        mla_layer_stats={"model": layer_stats},
        mla_stage_stats={"model": stage_stats},
    )
    report.document["metrics"].update(
        real_time_factor=span / (len(seconds) * duration),
        time_to_first_text_ms=float(np.mean(first_text) * 1000),
    )
    report.evidence["asr-timings.json"] = {
        "input": input_metadata,
        "audio_sha256": digest,
        "audio_samples": len(audio),
        "sample_rate": SAMPLE_RATE,
        "unpaced_seconds": seconds,
        "unpaced_span_seconds": span,
        "paced_first_text_seconds": first_text,
        "final_transcript": transcript,
    }
    report.save(output)
    print(json.dumps(report.document["metrics"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", required=True, help="model=<encoder archive>")
    parser.add_argument("--resources", type=Path, help="package resources; the runtime files sit beside the archive")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--audio", type=Path, help=f"a 16 kHz mono WAV of at least {RECORDING_SECONDS} s of speech")
    inputs.add_argument("--dataset", help=f"{DATASET}=<extracted dataset>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args()
    mpk = Path(args.mpk.removeprefix("model=")).resolve(strict=True)
    package = runtime_directory(mpk, args.resources.resolve(strict=True) if args.resources else None)
    if args.dataset:
        name, separator, path = args.dataset.partition("=")
        if name != DATASET or not separator:
            parser.error(f"--dataset must be {DATASET}=<directory>")
        audio, input_metadata = load_dataset(Path(path))
    else:
        audio = load_audio(args.audio)
        digest = hashlib.sha256(args.audio.read_bytes()).hexdigest()
        input_metadata = {"source": args.audio.name, "wav_sha256": digest}
    stats = mla_stats(mpk)
    with Transcriber(mpk, package) as transcriber:
        benchmark_pipeline(transcriber, audio, input_metadata, stats, args.output)


if __name__ == "__main__":
    main()
