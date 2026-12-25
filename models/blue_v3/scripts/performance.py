"""Measure BlueV3 from phoneme IDs to peak-limited 44.1 kHz audio on a DevKit, then each component alone.

See docs/getting-started.md for DevKit setup and commands.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import BlueV3
from model_inputs import fleurs
from model_inputs.package import model_package, runtime_directory
from utils.performance_helpers import InFlight, Throughput, core_report, parse_args

# Twelve prompts from the shortest to the longest phoneme count. Whole cycles keep the length mix at any speed.
PROMPTS = 12
# The phoneme IDs come from an external front end. Different IDs would change the timed work.
PROMPT_SHA256 = "af85c3a6e1282a048b571ea0f208fc394298d2abcd678fe7d708e0d712e3f181"
MEASURED_SENTENCES = 1_000
MIN_DURATION_S = 60
COMPONENT_SAMPLES = 1_000
# Sentences that denoise together. Each has one step on the vector estimator at a time.
IN_FLIGHT = BlueV3.QUEUE_DEPTH
# Threads that run the text models for the next sentences.
TEXT_WORKERS = 3


def select_prompts(tts: BlueV3, dataset_dir: Path) -> list[list[int]]:
    texts = sorted({recording.transcription for recording in fleurs.recordings(dataset_dir)})
    chunks = [tts.english_chunks(text) for text in texts]
    single = sorted((parts[0] for parts in chunks if len(parts) == 1), key=len)
    if len(single) < PROMPTS:
        raise ValueError(f"expected {PROMPTS} or more one-chunk FLEURS prompts, found {len(single)}")

    prompts = [single[index] for index in np.linspace(0, len(single) - 1, PROMPTS, dtype=int)]
    digest = hashlib.sha256(json.dumps(prompts, separators=(",", ":")).encode()).hexdigest()
    if digest != PROMPT_SHA256:
        raise ValueError(f"FLEURS phoneme IDs changed: expected SHA-256 {PROMPT_SHA256}, got {digest}")

    return prompts


def synthesize(tts: BlueV3, ids: list[int]) -> np.ndarray:
    return tts.limit_peak(tts.infer(tts.prepare_sentence(ids)))


def measure_latency(tts: BlueV3, prompts: list[list[int]]) -> list[float]:
    """Seconds from phoneme IDs to the complete waveform with nothing else in flight, after one cycle."""
    for ids in prompts:
        synthesize(tts, ids)

    seconds: list[float] = []
    ends = time.perf_counter() + MIN_DURATION_S
    while len(seconds) < MEASURED_SENTENCES or time.perf_counter() < ends:
        for ids in prompts:
            started = time.perf_counter()
            synthesize(tts, ids)
            seconds.append(time.perf_counter() - started)

    return seconds


def overlapped_audio(tts: BlueV3, prompts: list[list[int]]) -> Iterator[int]:
    """Yield each finished waveform's sample count, in input order, with every stage busy on a different sentence.

    This thread pulls a step, applies its guidance and queues the sentence's next step while the vector estimator
    runs the other sentences. The text models and the vocoder have their own threads.
    """
    inputs = itertools.cycle(prompts)

    def push(sentence: InFlight) -> None:
        tensors = tts.vector_inputs(sentence.prepared, sentence.latent, sentence.step)
        if not runner.push(tensors):
            raise RuntimeError(f"the vector estimator rejected step {sentence.step}")
        denoising.append(sentence)

    def finish(sentence: InFlight) -> int:
        return tts.limit_peak(tts.decode(sentence.prepared, sentence.latent)).size

    with ThreadPoolExecutor(TEXT_WORKERS) as text, ThreadPoolExecutor(1) as vocoder:
        prepared = deque(text.submit(tts.prepare_sentence, next(inputs)) for _ in range(IN_FLIGHT))
        # Steps come back in the order they were pushed.
        denoising: deque[InFlight] = deque()
        waveforms = deque()

        first = prepared[0].result()
        runner = tts.vector_runner(tts.vector_inputs(first, first.noise, 0))
        while True:
            while len(denoising) < IN_FLIGHT and (not denoising or prepared[0].done()):
                conditioning = prepared.popleft().result()
                prepared.append(text.submit(tts.prepare_sentence, next(inputs)))
                push(InFlight(conditioning, conditioning.noise))

            sentence = denoising.popleft()
            velocities = tts.output_array(runner.pull(tts.TIMEOUT_MS), "vector_estimator")
            sentence.latent = tts.guided_update(sentence.prepared, sentence.latent, velocities)
            sentence.step += 1

            if sentence.step < tts.DENOISING_STEPS:
                push(sentence)
            else:
                waveforms.append(vocoder.submit(finish, sentence))

            while waveforms and (waveforms[0].done() or len(waveforms) == IN_FLIGHT):
                yield waveforms.popleft().result()


def measure_throughput(tts: BlueV3, prompts: list[list[int]]) -> Throughput:
    """Count finished sentences and their valid audio over whole prompt cycles, after one cycle."""
    monitor = pyneat.TelemetryMonitor()
    # Stopping leaves steps in the estimator's queue, so whatever runs next needs new runners.
    with closing(tts), closing(overlapped_audio(tts, prompts)) as audio:
        for _ in prompts:
            next(audio)

        monitor.start()
        try:
            started = time.perf_counter()
            sentences = samples = 0
            while True:
                for _ in prompts:
                    samples += next(audio)
                    sentences += 1

                seconds = time.perf_counter() - started
                if sentences >= MEASURED_SENTENCES and seconds >= MIN_DURATION_S:
                    # Take both counts before the threads finish the sentences still in flight.
                    return Throughput(sentences, samples / tts.SAMPLE_RATE_HZ, seconds, monitor.stop())
        finally:
            if monitor.running():
                monitor.stop()


def component_inputs(tts: BlueV3, ids: list[int]) -> dict[str, list[pyneat.Tensor]]:
    """One sentence's first estimator call and its vocoder call."""
    prepared = tts.prepare_sentence(ids)

    return {
        "vector_estimator": tts.vector_inputs(prepared, prepared.noise, 0),
        "vocoder": [tts.tensor(tts.denoise(prepared))],
    }


def measure_component(name: str, model: pyneat.Model, inputs: list[pyneat.Tensor] | None = None) -> model_report.Report:
    """Measure one component alone on real inputs when given, or Core's synthetic inputs otherwise."""
    options = pyneat.BenchmarkOptions()
    source = "Core's synthetic inputs"
    if inputs is not None:
        options.inputs = inputs
        source = "its inputs for one FLEURS prompt"
    options.num_samples = COMPONENT_SAMPLES
    options.min_duration_ms = MIN_DURATION_S * 1000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True

    model_report.log(f"measuring {name} alone")
    benchmark = model.benchmark(options)
    model_report.log(f"{name} alone: {benchmark.fps:.1f} inferences/s, mean latency {benchmark.latency_ms:.2f} ms")

    return model_report.from_performance(
        benchmark,
        {name: model},
        workload=(
            f"{name} alone: {source} through the options the whole model loads it with, without "
            "the CPU work between components"
        ),
    )


def save_report(
    output: Path,
    prompts: list[list[int]],
    latencies: list[float],
    throughput: Throughput,
    models: dict[str, pyneat.Model],
    components: dict[str, model_report.Report],
) -> None:
    benchmark = core_report(latencies, throughput)
    lengths = [len(ids) for ids in prompts]
    workload = (
        f"{len(prompts)} single-chunk FLEURS English test prompts ({min(lengths)} to {max(lengths)} tokens), "
        f"Noa voice. From phoneme IDs through CPU duration and text encoding, {BlueV3.DENOISING_STEPS} batch-2 "
        "vector calls with CPU guidance and Euler steps, then vocoder and peak-limited PCM. Latency is one sentence "
        f"at a time. Throughput uses {TEXT_WORKERS} CPU workers and up to {IN_FLIGHT} sentences on the vector "
        "estimator. Not timed: text normalization and phonemization."
    )
    report = model_report.from_performance(
        benchmark, models, workload=workload, telemetry=throughput.telemetry, components=components
    )
    # Sentences per second depend on their length, so also report seconds of audio per second.
    report.document["metrics"]["tts_rtfx"] = throughput.audio_seconds / throughput.seconds
    report.save(output)

    print(
        f"{benchmark.fps:.2f} sentences/s and {report.document['metrics']['tts_rtfx']:.1f} s of audio per second over "
        f"{throughput.sentences} sentences in {throughput.seconds:.1f} s; latency {benchmark.latency_ms:.1f} ms"
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(__doc__, argv)

    runtime_dir = runtime_directory(
        args.mpks["vector_estimator"],
        args.resources,
        component="vector_estimator",
        folder=BlueV3.RUNTIME_DIR,
        marker="text_encoder.onnx",
    )

    # Keep the staged package available until the last measurement that may read its MPKs.
    with model_package("blue_v3", args.mpks, {BlueV3.RUNTIME_DIR: runtime_dir}) as model_package_dir:
        with BlueV3(model_package_dir) as tts:
            prompts = select_prompts(tts, args.dataset_dir)
            latencies = measure_latency(tts, prompts)
            throughput = measure_throughput(tts, prompts)
            inputs = component_inputs(tts, prompts[len(prompts) // 2])

        # The whole model's runners are closed, so nothing else runs on the MLA.
        models = {"vector_estimator": tts.vector_estimator, "vocoder": tts.vocoder}
        components = {name: measure_component(name, model, inputs[name]) for name, model in models.items()}

        save_report(args.output, prompts, latencies, throughput, models, components)


if __name__ == "__main__":
    main()
