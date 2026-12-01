"""Measure Nemotron 3.5 ASR Streaming on a DevKit: complete transcription of 30 s of speech and time to first text.

Usage: PYTHONPATH=tools python performance.py --mpk encoder_mpk.tar.gz \
    --dataset fleurs-en-us-test=extracted-dataset --output results

The input is the first 30 s of FLEURS English test speech: its recordings concatenated in filename order and cut
at 480,000 samples, without added silence. --audio takes a local PCM16 or float32 WAV of at least 30 s instead.

The unpaced pass transcribes that stream over and over and gives latency, throughput and the real-time factor:
log-mel extraction, encoder calls and the INT8 CPU predictor and joiner, with overlapping context counted once in
the audio duration. A separate paced pass waits for each chunk's audio, lookahead included, before it processes
the chunk. Time to first text runs from the first audio sample to the first non-whitespace text, so leading
silence counts. Loading, WAV decoding and warm-up are outside both passes.

The model runs through benchmark_runtime.py, which accuracy.py shares; neither is shipped in the model download.
Core records no execution plan for that route, so the report says so in its place. The encoder's MLA layer and
stage stats come from Core's own benchmark of the MPK, which runs before the pipeline loads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import model_report
import numpy as np
from benchmark_runtime import SAMPLE_RATE, Transcriber, read_audio, runtime_directory

DATASET = "fleurs-en-us-test"
LANGUAGE = "en-US"  # same as accuracy.LANGUAGE, so both stages run the model with one prompt
# Enough speech for most chunks to run with the encoder's attention memory full, as in a long stream.
BENCHMARK_SECONDS = 30
WARMUP_RECORDINGS = 2
# The unpaced pass runs at least this many streams and at least this long, whichever ends later.
MEASURED_RECORDINGS = 10
MIN_DURATION_S = 60
FIRST_TEXT_TRIALS = 5


class UnavailableExecutionPlan:
    """Stands in for the encoder's pyneat.Model where model_report asks each component for its execution plan.

    model_report records `model.execution_plan().to_json()`. A Model's plan describes the route Model.build
    takes, with float32 cast stages this benchmark never runs, and Core exports no plan for the hand-built Graph
    that does run. The report therefore records that the plan is unavailable and why.
    """

    def execution_plan(self) -> UnavailableExecutionPlan:
        return self

    def to_json(self) -> str:
        return json.dumps(
            {
                "status": "unavailable",
                "reason": "Core cannot export a Model execution plan for this inference-only Graph route",
            }
        )


def mla_stats(mpk: Path) -> tuple[dict[str, object], dict[str, object]]:
    """Core's MLA layer and stage stats for the encoder MPK, in the shape Core saves them. Their throughput is not
    the pipeline's, so Core's default run serves. It runs while no other Run holds the MLA."""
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


def load_audio(path):
    audio = read_audio(path)
    if len(audio) < BENCHMARK_SECONDS * SAMPLE_RATE:
        raise ValueError(
            f"{path} holds {len(audio) / SAMPLE_RATE:.1f} s; use at least {BENCHMARK_SECONDS} s of real speech"
        )
    return audio


def load_dataset(directory):
    """The first BENCHMARK_SECONDS of FLEURS test audio in filename order, and which recordings it came from."""
    rows = [line.split("\t") for line in (directory / "test.tsv").read_text(encoding="utf-8").splitlines()]
    if not rows or any(len(row) != 7 for row in rows):
        raise ValueError(f"expected the original seven-column FLEURS test.tsv in {directory}")
    filenames = [row[1] for row in rows]
    if len(set(filenames)) != len(filenames) or any(
        Path(name).name != name or not name.endswith(".wav") for name in filenames
    ):
        raise ValueError(f"expected unique WAV file names without folders in {directory / 'test.tsv'}")
    pieces, selected, remaining = [], [], BENCHMARK_SECONDS * SAMPLE_RATE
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
        raise ValueError(f"{directory} holds less than {BENCHMARK_SECONDS} seconds of audio")
    return np.concatenate(pieces), {"source": DATASET, "recordings": selected}


def available_samples(transcriber, index, total):
    """The audio a live stream must have delivered before the runtime can process chunk `index`."""
    start, size = transcriber.audio_window(index)
    return min(total, start + size)


def transcribe_recording(transcriber, audio):
    started = time.perf_counter()
    text = ""
    for text in transcriber.transcribe(audio, LANGUAGE):
        pass
    elapsed = time.perf_counter() - started
    if not text.strip():
        raise RuntimeError("No visible text: use speech audio and check the runtime before benchmarking")
    return elapsed, text


def time_to_first_text(transcriber, audio):
    """Seconds from the first audio sample to the first visible text when the audio arrives in real time."""
    started = time.perf_counter()
    iterator = transcriber.transcribe(audio, LANGUAGE)
    try:
        index = 0
        while True:
            ready = available_samples(transcriber, index, len(audio)) / SAMPLE_RATE
            delay = started + ready - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            try:
                text = next(iterator)
            except StopIteration:
                raise RuntimeError("No visible text in the paced recording") from None
            if text.strip():
                return time.perf_counter() - started
            index += 1
    finally:
        iterator.close()


def benchmark_pipeline(transcriber, audio, input_metadata, output, mla_layer_stats, mla_stage_stats):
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
    # Each call starts from fresh predictor and encoder states, with the models and the Run still loaded.
    first_text = [time_to_first_text(transcriber, audio) for _ in range(FIRST_TEXT_TRIALS)]

    duration = len(audio) / SAMPLE_RATE
    benchmark = pyneat.BenchmarkReport()
    benchmark.latency_ms = float(np.mean(seconds) * 1000)
    for percentile in (50, 95, 99):
        setattr(benchmark, f"latency_p{percentile}_ms", float(np.percentile(seconds, percentile) * 1000))
    benchmark.fps = len(seconds) / span
    benchmark.throughput_duration_ms = span * 1000
    benchmark.throughput_samples = len(seconds)
    digest = hashlib.sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest()
    chunk_ms = transcriber.config["chunk_ms"]
    report = model_report.from_performance(
        benchmark,
        {"model": UnavailableExecutionPlan()},
        telemetry=telemetry,
        mla_layer_stats={"model": mla_layer_stats},
        mla_stage_stats={"model": mla_stage_stats},
        workload=(
            f"One {duration:.3f} s 16 kHz mono stream from {input_metadata['source']}, float32 PCM SHA-256 {digest}; "
            f"{chunk_ms} ms cached chunks; {LANGUAGE} language prompt, as the accuracy stage uses. "
            "Full log-mel frontend, BF16 encoder and INT8 CPU predictor/joiner, one recording at a time. "
            "Latency is unpaced full-recording transcription; throughput is recordings/s. "
            "RTF is unpaced processing seconds / unique audio seconds (overlap counted once). "
            f"Time to first text is the mean of {FIRST_TEXT_TRIALS} paced replays from first audio sample to first "
            "visible text, including input buffering/lookahead and leading silence. Models stay loaded; "
            "WAV decoding and warm-up are excluded. MLA layer and stage stats come from a separate Core benchmark "
            "of the encoder MPK before the pipeline loads. Core exposes no execution plan for this inference-only "
            "Graph route."
        ),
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
        "language": LANGUAGE,
        "unpaced_seconds": seconds,
        "unpaced_span_seconds": span,
        "paced_first_text_seconds": first_text,
        "final_transcript": transcript,
    }
    report.evidence["encoder-run.json"] = json.loads(transcriber.run.json())
    report.save(output)
    print(json.dumps(report.document["metrics"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", required=True, help="encoder archive, optionally model=path")
    parser.add_argument("--resources", type=Path, help="package resources; defaults to the encoder's directory")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--audio", type=Path, help=f"a speech WAV of at least {BENCHMARK_SECONDS} s")
    inputs.add_argument("--dataset", help=f"{DATASET}=extracted-dataset")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args()
    mpk = Path(args.mpk.removeprefix("model=")).resolve(strict=True)
    package = runtime_directory(mpk, args.resources.resolve(strict=True) if args.resources else None)
    if args.dataset:
        name, separator, path = args.dataset.partition("=")
        if name != DATASET or not separator:
            parser.error(f"--dataset must be {DATASET}=directory")
        audio, input_metadata = load_dataset(Path(path))
    else:
        audio = load_audio(args.audio)
        input_metadata = {"source": args.audio.name, "wav_sha256": hashlib.sha256(args.audio.read_bytes()).hexdigest()}

    # Core's MLA profile is its own run on the MLA, so it ends before the transcriber's Run starts.
    mla_layer_stats, mla_stage_stats = mla_stats(mpk)
    with Transcriber(mpk, package) as transcriber:
        benchmark_pipeline(transcriber, audio, input_metadata, args.output, mla_layer_stats, mla_stage_stats)


if __name__ == "__main__":
    main()
