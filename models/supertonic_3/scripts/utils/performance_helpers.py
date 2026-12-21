"""Support performance.py for Supertonic 3: package staging, runner setup, threaded stage coordination, report
assembly and CLI argument parsing.

The timed operations, warm-up and sample counts, perf_counter() calls and TelemetryMonitor stay in performance.py.
"""

from __future__ import annotations

import argparse
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyneat
from inference import PreparedSentence, Supertonic3
from model_inputs.package import model_package, runtime_directory


def percentile_ms(seconds: list[float], percentile: float) -> float:
    return float(np.percentile(seconds, percentile) * 1000)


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


def pull(runner: pyneat.ModelRunner, name: str, timeout_ms: int) -> np.ndarray:
    result = runner.pull(timeout_ms)
    return Supertonic3.first_output(result, name, timeout_ms)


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


def core_report(latencies: list[float], throughput: Throughput) -> pyneat.BenchmarkReport:
    """Fill Core's BenchmarkReport fields from the measured latency list and throughput span."""
    benchmark_report = pyneat.BenchmarkReport()
    benchmark_report.latency_ms = float(np.mean(latencies) * 1000)
    benchmark_report.latency_p50_ms = percentile_ms(latencies, 50)
    benchmark_report.latency_p95_ms = percentile_ms(latencies, 95)
    benchmark_report.latency_p99_ms = percentile_ms(latencies, 99)

    benchmark_report.fps = throughput.rate
    benchmark_report.throughput_duration_ms = throughput.seconds * 1000
    benchmark_report.throughput_samples = throughput.sentences

    return benchmark_report


def parse_mpks(values: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(mpks) != len(values) or list(mpks) != ["vector_estimator", "vocoder"]:
        raise SystemExit("--mpk must name vector_estimator=<path> then vocoder=<path>")

    return {name: Path(path) for name, path in mpks.items()}


def parse_args(description: str | None, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=path, for each component")
    parser.add_argument(
        "--resources", type=Path, required=True, help="directory holding the package's supertonic-3 folder"
    )
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    return parser.parse_args(argv)
