"""Support performance.py for BlueV3: the command line and the report of the timed values."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyneat
from inference import PreparedSentence
from model_report.performance import parse_mpks

DATASET = "fleurs-en-us-test"
COMPONENTS = ("vector_estimator", "vocoder")


@dataclass
class InFlight:
    """One sentence between its denoising steps."""

    prepared: PreparedSentence
    latent: np.ndarray
    step: int = 0


@dataclass(frozen=True)
class Throughput:
    """The measured span: finished sentences, their valid audio, and the board telemetry over the same time."""

    sentences: int
    audio_seconds: float
    seconds: float
    telemetry: pyneat.Telemetry


def core_report(latencies: list[float], throughput: Throughput) -> pyneat.BenchmarkReport:
    report = pyneat.BenchmarkReport()
    report.latency_ms = float(np.mean(latencies) * 1000)
    report.latency_p50_ms, report.latency_p95_ms, report.latency_p99_ms = (
        float(value * 1000) for value in np.percentile(latencies, [50, 95, 99])
    )
    report.fps = throughput.sentences / throughput.seconds
    report.throughput_duration_ms = throughput.seconds * 1000
    report.throughput_samples = throughput.sentences

    return report


def parse_args(description: str | None, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=path, for each component")
    parser.add_argument("--resources", type=Path, help="directory holding the package's blue_v3 folder")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args(argv)

    args.mpks = parse_mpks(args.mpk, COMPONENTS)
    name, _, directory = args.dataset.partition("=")
    if name != DATASET or not directory:
        parser.error(f"--dataset must be {DATASET}=<directory>, not {args.dataset!r}")
    args.dataset_dir = Path(directory)

    return args
