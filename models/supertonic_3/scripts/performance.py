r"""Benchmark Supertonic 3 with Neat Core and save its report.

The script times one 192-character sentence from its text to its waveform, as infer() returns it: the duration predictor
and text encoder on the CPU, real masks and RoPE tables from the predicted duration, fresh seeded noise, eight denoising
steps of the vector estimator with classifier-free guidance and the masked Euler update on the CPU between them, the
vocoder, then the check and trim of its audio to the predicted duration. Writing a WAV file is not timed. A batch-2
vector estimator runs both guidance branches of a step in one call, and a batch-1 one in two calls. The latency pass
runs one sentence at a time. The throughput pass keeps up to four sentences in flight with one thread per stage: the CPU
front end, the vector estimator with its noise and updates, and the vocoder with the trim. Throughput is finished
waveforms per second. Each component is then measured alone with Core's benchmark on synthetic inputs.

It takes no --dataset. Put the Supertone/supertonic-3 files that model.yaml lists under resources in
package/supertonic-3/, as the unzipped model package holds them. Then run it in the DevKit shell from steps 7 and 8 of
docs/getting-started.md, with scripts/requirements-performance.txt installed:

    build=build/supertonic_3/w8a16_w16a16
    ~/pyneat/bin/python models/supertonic_3/scripts/performance.py \
        --mpk vector_estimator=$build/vector_estimator/supertonic_3_w8a16_w16a16_vector_estimator_mpk.tar.gz \
        --mpk vocoder=$build/vocoder/supertonic_3_w8a16_w16a16_vocoder_mpk.tar.gz \
        --resources package \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json for the whole model and
vector_estimator-benchmark-report.json and vocoder-benchmark-report.json beside it.
"""

from __future__ import annotations

import argparse
import queue
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import PreparedSentence, Supertonic3, Voice
from model_inputs.package import model_package, runtime_directory

# A 183-character English sentence that reaches the compiled 192-character limit once wrapped in <en>...</en>.
SENTENCE = (
    "The morning train to the coast leaves at seven, stops at every small town along the river, and reaches "
    "the harbor just before noon, when the fishing boats return and the market opens."
)
VOICE = Supertonic3.DEFAULT_VOICE
LANGUAGE = Supertonic3.DEFAULT_LANGUAGE
STEPS = Supertonic3.DENOISING_STEPS
LATENT_SHAPE = Supertonic3.LATENT_SHAPE

WARMUP_SENTENCES = 10
MEASURED_SENTENCES = 200
MIN_DURATION_S = 60
# Core's runs of each component alone, after the whole model, measure as many samples as a single-component benchmark.
COMPONENT_SAMPLES = 1_000
TIMEOUT_MS = Supertonic3.TIMEOUT_MS
# Sentences the throughput pass keeps in flight; each has one step on the vector estimator at a time.
IN_FLIGHT = 4


def percentile_ms(seconds: list[float], percentile: float) -> float:
    return float(np.percentile(seconds, percentile) * 1000)


def measure_component(name: str, model: pyneat.Model) -> model_report.Report:
    """One component on its own, after the whole model: Core's benchmark of the Model the whole model ran, with its
    options and Core's synthetic inputs, giving its latency, throughput, power and MLA stats. These never enter the
    whole model's numbers."""
    options = pyneat.BenchmarkOptions()
    options.num_samples = COMPONENT_SAMPLES
    options.min_duration_ms = MIN_DURATION_S * 1000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True

    model_report.log(f"measuring {name} alone")
    benchmark_result = model.benchmark(options)
    model_report.log(
        f"{name} alone: {benchmark_result.fps:.1f} inferences/s, mean latency {benchmark_result.latency_ms:.2f} ms"
    )

    return model_report.from_performance(
        benchmark_result,
        {name: model},
        workload=(
            f"{name} alone: Core's synthetic inputs through the options the whole model loads it with, without "
            "the CPU work between components"
        ),
    )


def build_runner(model: pyneat.Model, seeds: list[pyneat.Tensor], queue_depth: int) -> pyneat.ModelRunner:
    run_options = pyneat.RunOptions()
    run_options.queue_depth = queue_depth
    run_options.output_memory = pyneat.OutputMemory.Owned

    return model.build(seeds, run_options=run_options)


def find_runtime_data(mpks: dict[str, Path], resources: Path) -> Path:
    """Find supertonic_runtime_data.npz in resources or beside the compiled MPKs."""
    roots = [resources]
    for component, path in mpks.items():
        roots.append(path.parent)
        if path.parent.name == component:
            roots.append(path.parent.parent)

    for root in roots:
        candidate = root / Supertonic3.RUNTIME_DATA_FILE
        if candidate.is_file():
            return candidate.absolute()

    raise FileNotFoundError(
        f"no {Supertonic3.RUNTIME_DATA_FILE} in resources {resources} or beside {mpks['vector_estimator']}"
    )


@contextmanager
def stage_package(mpks: dict[str, Path], resources: Path) -> Iterator[Path]:
    """Present the verified MPKs, supertonic-3 resources, and runtime tables as one package directory."""
    supertone_dir = runtime_directory(
        mpks["vector_estimator"],
        resources,
        component="vector_estimator",
        folder=Supertonic3.SUPERTONE_DIR,
        marker="onnx/unicode_indexer.json",
    )
    runtime_data = find_runtime_data(mpks, resources)

    with model_package("supertonic_3", mpks, {Supertonic3.SUPERTONE_DIR: supertone_dir}) as base_dir:
        existing_runtime = base_dir / Supertonic3.RUNTIME_DATA_FILE
        if existing_runtime.is_file() and existing_runtime.resolve() == runtime_data.resolve():
            yield base_dir
            return

        with tempfile.TemporaryDirectory() as folder:
            package_dir = Path(folder)
            for entry in base_dir.iterdir():
                if entry.name != Supertonic3.RUNTIME_DATA_FILE:
                    (package_dir / entry.name).symlink_to(entry)
            (package_dir / Supertonic3.RUNTIME_DATA_FILE).symlink_to(runtime_data)
            yield package_dir


@dataclass
class InFlight:
    """One sentence on the vector estimator: its prepared conditioning, latent, step, and pulled velocities."""

    prepared: PreparedSentence
    latent: np.ndarray
    step: int = 0
    velocities: list[np.ndarray] = field(default_factory=list)


class Pipeline:
    """Timed multi-stage pipeline reusing Supertonic3's configured models and real conditioning operations."""

    def __init__(self, tts: Supertonic3, voice: Voice) -> None:
        self.tts = tts
        self.voice = voice
        self.batch = tts.vector_batch_size
        self.calls_per_step = 1 if self.batch == 2 else 2

        seed_prepared = self.front_end()
        seed_latent = tts.initial_latent(seed_prepared)

        # Every in-flight sentence may have one step's calls queued, so a push never waits on a full queue.
        depth = IN_FLIGHT * self.calls_per_step
        seeds = tts.vector_inputs(seed_prepared, seed_latent, 0)[0]
        self.vector = build_runner(tts.vector_estimator, seeds, depth)
        try:
            self.vocoder = build_runner(tts.vocoder, [Supertonic3.tensor(seed_latent)], IN_FLIGHT)
        except BaseException:
            self.vector.close()
            raise

    def front_end(self) -> PreparedSentence:
        """Runs the real CPU duration predictor and text encoder and builds real masks and RoPE tables."""
        return self.tts.prepare_sentence(SENTENCE, self.voice, LANGUAGE)

    def run(self) -> np.ndarray:
        """One sentence from its text to the trimmed waveform, through the same operations as infer()."""
        prepared = self.front_end()
        latent = self.tts.initial_latent(prepared)

        for step in range(STEPS):
            velocities: list[np.ndarray] = []
            for inputs in self.tts.vector_inputs(prepared, latent, step):
                result = self.vector.run(inputs, timeout_ms=TIMEOUT_MS)
                output = Supertonic3.first_output(result, "vector_estimator", TIMEOUT_MS)
                velocities.extend(output.reshape(-1, *LATENT_SHAPE))

            latent = Supertonic3.guided_update(latent, velocities, prepared.latent_mask)

        result = self.vocoder.run([Supertonic3.tensor(latent)], timeout_ms=TIMEOUT_MS)
        waveform = Supertonic3.first_output(result, "vocoder", TIMEOUT_MS)
        return Supertonic3.trim_waveform(waveform, prepared.duration_s)

    def close(self) -> None:
        try:
            self.vector.close()
        finally:
            self.vocoder.close()


def measure_latency(pipeline: Pipeline) -> list[float]:
    """Seconds per sentence with nothing else in flight, after the warm-up."""
    for _ in range(WARMUP_SENTENCES):
        pipeline.run()

    seconds: list[float] = []
    ends = time.perf_counter() + MIN_DURATION_S
    while len(seconds) < MEASURED_SENTENCES or time.perf_counter() < ends:
        started = time.perf_counter()
        pipeline.run()
        seconds.append(time.perf_counter() - started)

    return seconds


@dataclass(frozen=True)
class Throughput:
    """The measured span of the throughput pass: the finished waveforms, how long they took, and the board
    telemetry sampled over the same span."""

    sentences: int
    seconds: float
    telemetry: pyneat.Telemetry

    @property
    def rate(self) -> float:
        return self.sentences / self.seconds


def push(runner: pyneat.ModelRunner, inputs: list[pyneat.Tensor], name: str) -> None:
    if not runner.push(inputs):
        raise RuntimeError(f"the {name} rejected an input")


def pull(runner: pyneat.ModelRunner, name: str) -> np.ndarray:
    result = runner.pull(TIMEOUT_MS)
    return Supertonic3.first_output(result, name, TIMEOUT_MS)


def run_together(*stages: Callable[[], None], stop: threading.Event, runners: tuple[pyneat.ModelRunner, ...]) -> None:
    """Run each stage on its own thread. The first failure stops every stage and ends every runner's input,
    and is raised once all stages stop. Each stage waits in Core or on a queue with the GIL released."""
    errors: list[BaseException] = []

    def run(stage: Callable[[], None]) -> None:
        try:
            stage()
        except BaseException as error:
            errors.append(error)
            stop.set()
            for runner in runners:
                runner.close_input()

    threads = [threading.Thread(target=run, args=(stage,), name=stage.__name__) for stage in stages]
    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    if errors:
        raise errors[0]


def measure_throughput(pipeline: Pipeline) -> Throughput:
    """Sentences per second and board telemetry with up to IN_FLIGHT sentences in flight. The measured span starts
    after WARMUP_SENTENCES waveforms and lasts at least MEASURED_SENTENCES sentences and MIN_DURATION_S seconds."""
    monitor = pyneat.TelemetryMonitor()
    stop = threading.Event()
    # Prepared sentences from the CPU front end, then None once the front end stops.
    ready: queue.Queue[PreparedSentence | None] = queue.Queue(maxsize=IN_FLIGHT)
    # The vocoder returns waveforms in the order the sentences were pushed.
    durations: deque[float] = deque()
    throughput: Throughput | None = None

    def front_end() -> None:
        try:
            while not stop.is_set():
                prepared = pipeline.front_end()
                while not stop.is_set():
                    try:
                        ready.put(prepared, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        finally:
            # A failed denoise stage reads no more, so the end marker must not wait for room forever.
            try:
                ready.put(None, timeout=TIMEOUT_MS / 1000)
            except queue.Full:
                pass

    def denoise() -> None:
        # Calls come back in the order they were pushed, so each pulled output belongs to the oldest call.
        pending: deque[InFlight] = deque()
        in_flight, accepting = 0, True

        def start(sentence: InFlight) -> None:
            for inputs in pipeline.tts.vector_inputs(sentence.prepared, sentence.latent, sentence.step):
                push(pipeline.vector, inputs, "vector estimator")
                pending.append(sentence)

        try:
            while accepting or in_flight:
                while accepting and in_flight < IN_FLIGHT:
                    try:
                        prepared = ready.get(block=in_flight == 0, timeout=None if in_flight == 0 else 0)
                    except queue.Empty:
                        break
                    if prepared is None:
                        accepting = False
                        break
                    start(InFlight(prepared, pipeline.tts.initial_latent(prepared)))
                    in_flight += 1

                if not in_flight:
                    continue

                sentence = pending.popleft()
                output = pull(pipeline.vector, "vector estimator")
                sentence.velocities.extend(output.reshape(-1, *LATENT_SHAPE))
                if len(sentence.velocities) < 2:
                    continue

                sentence.latent = Supertonic3.guided_update(
                    sentence.latent, sentence.velocities, sentence.prepared.latent_mask
                )
                sentence.velocities, sentence.step = [], sentence.step + 1

                if sentence.step < STEPS:
                    start(sentence)
                else:
                    durations.append(sentence.prepared.duration_s)
                    push(pipeline.vocoder, [Supertonic3.tensor(sentence.latent)], "vocoder")
                    in_flight -= 1
        finally:
            pipeline.vocoder.close_input()

    def vocode() -> None:
        nonlocal throughput
        outputs, started = 0, 0.0

        while (result := pipeline.vocoder.pull(TIMEOUT_MS)).tensors:
            waveform = Supertonic3.first_output(result, "vocoder", TIMEOUT_MS)
            Supertonic3.trim_waveform(waveform, durations.popleft())
            outputs += 1
            if outputs == WARMUP_SENTENCES:
                monitor.start()
                started = time.perf_counter()
            elif outputs > WARMUP_SENTENCES and throughput is None:
                sentences, seconds = outputs - WARMUP_SENTENCES, time.perf_counter() - started
                if sentences >= MEASURED_SENTENCES and seconds >= MIN_DURATION_S:
                    throughput = Throughput(sentences, seconds, monitor.stop())
                    stop.set()

        if durations:
            raise RuntimeError(f"the vocoder stalled: {outputs} of {outputs + len(durations)} sentences came out")

        if throughput is None:
            raise RuntimeError("the pipeline stopped before the measured span ended")

    try:
        run_together(front_end, denoise, vocode, stop=stop, runners=(pipeline.vector, pipeline.vocoder))
    finally:
        # A failure inside the measured span leaves the monitor running.
        if monitor.running():
            monitor.stop()

    return throughput


def benchmark(tts: Supertonic3, voice: Voice) -> tuple[list[float], Throughput]:
    """The whole model's latency and throughput on the benchmark sentence, closing runners before returning."""
    pipeline = Pipeline(tts, voice)
    try:
        latencies = measure_latency(pipeline)
        throughput = measure_throughput(pipeline)
    finally:
        pipeline.close()

    return latencies, throughput


def save_report(
    output: Path,
    tts: Supertonic3,
    latencies: list[float],
    throughput: Throughput,
    models: dict[str, pyneat.Model],
    components: dict[str, model_report.Report],
) -> None:
    benchmark_report = pyneat.BenchmarkReport()
    benchmark_report.latency_ms = float(np.mean(latencies) * 1000)
    benchmark_report.latency_p50_ms = percentile_ms(latencies, 50)
    benchmark_report.latency_p95_ms = percentile_ms(latencies, 95)
    benchmark_report.latency_p99_ms = percentile_ms(latencies, 99)

    benchmark_report.fps = throughput.rate
    benchmark_report.throughput_duration_ms = throughput.seconds * 1000
    benchmark_report.throughput_samples = throughput.sentences

    calls = "one batch-2 call" if tts.vector_batch_size == 2 else "two batch-1 calls"
    workload = (
        f"A {Supertonic3.MAX_LENGTH}-character {LANGUAGE} sentence with voice {VOICE}: "
        f"the duration predictor and text encoder on the CPU, real masks and RoPE tables from the predicted "
        f"duration, fresh seeded noise, {STEPS} vector-estimator steps of {calls} each with guidance and the masked "
        f"Euler update on the CPU, the vocoder, then the check and trim of its audio to the predicted duration. "
        f"Latency is one sentence at a time; throughput, in sentences per second, keeps up to {IN_FLIGHT} "
        "sentences in flight with one thread per stage. "
        "Not timed: loading the voice and WAV encoding."
    )
    report = model_report.from_performance(
        benchmark_report,
        models,
        workload=workload,
        telemetry=throughput.telemetry,
        components=components,
    )
    report.save(output)

    print(
        f"{benchmark_report.fps:.2f} sentences/s over {throughput.sentences} sentences in {throughput.seconds:.1f} s; "
        f"latency {benchmark_report.latency_ms:.1f} ms"
    )


def parse_mpks(values: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(mpks) != len(values) or list(mpks) != ["vector_estimator", "vocoder"]:
        raise SystemExit("--mpk must name vector_estimator=<path> then vocoder=<path>")

    return {name: Path(path) for name, path in mpks.items()}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=path, for each component")
    parser.add_argument(
        "--resources", type=Path, required=True, help="directory holding the package's supertonic-3 folder"
    )
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    mpks = parse_mpks(args.mpk)

    # Keep the staged package available until every measurement that may read its MPKs has finished.
    with stage_package(mpks, args.resources) as model_package_dir:
        with Supertonic3(model_package_dir) as tts:
            voice = tts.load_voice(VOICE)
            tts.infer(SENTENCE, voice, LANGUAGE)

        # Reuse the configured models and CPU sessions once the precheck has closed its runners.
        latencies, throughput = benchmark(tts, voice)

        models = {"vector_estimator": tts.vector_estimator, "vocoder": tts.vocoder}
        # Each component alone, once the whole model's pipeline has closed, so nothing else runs on the MLA.
        components = {name: measure_component(name, model) for name, model in models.items()}

        save_report(args.output, tts, latencies, throughput, models, components)


if __name__ == "__main__":
    main()
