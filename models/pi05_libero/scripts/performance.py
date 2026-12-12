"""Measure how fast the π0.5 LIBERO deployment turns one LIBERO observation into a chunk of actions on a DevKit.

Usage: PYTHONPATH=tools python performance.py --deployment <deployment folder> \
    --dataset libero-lerobot=<extracted dataset> --output <directory>

The workload is the package's own recorded requests under fixtures/: each holds the two 256 x 256 camera images,
the 8-value robot state, the task instruction and the flow-matching noise of one LIBERO frame. One step is one
request to pyneat.VisionLanguageActionModel, from the uint8 images to the 50 x 7 actions in robot units: the images'
preprocessing, the instruction and state prompt, the vision-language prefix and the action expert's flow-matching
steps. The runner passes the
accuracy dataset as for every model with one; it holds only the episode manifest, so the measurement reads nothing
from it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
from model_report import from_performance, log

DATASET = "libero-lerobot"
# The package's camera order, as the recorded requests name their images: the agent view, then the wrist.
CAMERAS = ("observation.images.image", "observation.images.image2")
# Passes that are not timed: the first loads the graphs onto the MLA and fills the caches.
WARMUP_PASSES = 2
# Enough passes over the recorded requests that the latency percentiles rest on 80 or more requests.
TIMED_PASSES = 10
NO_EXECUTION_PLAN = "VisionLanguageActionModel exports no execution plan"
MLA_LAYER_STATS = {"status": "not requested", "layers": []}
MLA_STAGE_STATS = {"status": "not requested", "stages": []}


class ModelWithoutExecutionPlan:
    """Stands in for the model in the report's models, with the reason in the execution plan's place."""

    def execution_plan(self) -> ModelWithoutExecutionPlan:
        return self

    def to_json(self) -> str:
        return json.dumps({"status": "unavailable", "reason": NO_EXECUTION_PLAN})


def recorded_requests(deployment: Path) -> list[dict[str, Any]]:
    """Each recorded request of the package, in fixtures.json's order."""
    fixtures = deployment / "fixtures"
    samples = json.loads((fixtures / "fixtures.json").read_text(encoding="utf-8"))["samples"]
    if not samples:
        raise SystemExit(f"{fixtures / 'fixtures.json'} lists no recorded request")
    requests = []
    for sample in samples:
        folder = fixtures / sample["id"]
        requests.append({
            "images": [np.load(folder / "request" / f"{camera}.npy") for camera in CAMERAS],
            "state": np.load(folder / "request" / "state.npy"),
            "instruction": (folder / "request" / "instruction.txt").read_text(encoding="utf-8"),
            "noise": np.load(folder / "noise.npy"),
        })
    return requests


def run_request(model: Any, recorded: dict[str, Any]) -> np.ndarray:
    import pyneat

    request = pyneat.ActionRequest()
    # The runtime exports the arrays through DLPack, which needs writable memory.
    request.images = [np.array(image, copy=True) for image in recorded["images"]]
    request.state = [np.array(recorded["state"], dtype=np.float32, copy=True)]
    request.instruction = recorded["instruction"]
    request.noise = [np.array(recorded["noise"], dtype=np.float32, copy=True)]
    return model.run(request).actions[0].to_numpy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--deployment", type=Path, required=True, help="the build's deployment folder")
    parser.add_argument("--dataset", help=f"{DATASET}=<extracted dataset>, which the runner passes; not read")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args(argv)
    if args.dataset and not args.dataset.startswith(f"{DATASET}="):
        parser.error(f"--dataset must be {DATASET}=<directory>")
    import pyneat

    deployment = args.deployment.resolve(strict=True)
    requests = recorded_requests(deployment)
    model = pyneat.VisionLanguageActionModel(str(deployment))
    for _ in range(WARMUP_PASSES):
        for recorded in requests:
            run_request(model, recorded)
    monitor = pyneat.TelemetryMonitor()
    latencies = []
    monitor.start()
    started = time.perf_counter()
    try:
        for _ in range(TIMED_PASSES):
            for recorded in requests:
                step_started = time.perf_counter()
                run_request(model, recorded)
                latencies.append(time.perf_counter() - step_started)
        span = time.perf_counter() - started
    finally:
        telemetry = monitor.stop()
    log(f"{len(latencies)} requests in {span:.1f} s")

    percentiles = statistics.quantiles(latencies, n=100, method="inclusive")
    benchmark = pyneat.BenchmarkReport()
    benchmark.latency_ms = statistics.fmean(latencies) * 1000
    benchmark.latency_p50_ms, benchmark.latency_p95_ms, benchmark.latency_p99_ms = (
        percentiles[percent - 1] * 1000 for percent in (50, 95, 99)
    )
    benchmark.fps = len(latencies) / span
    benchmark.throughput_duration_ms = span * 1000
    benchmark.throughput_samples = len(latencies)
    report = from_performance(
        benchmark,
        {"model": ModelWithoutExecutionPlan()},
        workload=(
            f"The package's {len(requests)} recorded LIBERO requests, each two 256x256 uint8 camera images, an "
            "8-value robot state, a task instruction and fixed flow-matching noise, run one after another through "
            f"pyneat.VisionLanguageActionModel to a 50x7 action chunk in robot units, {TIMED_PASSES} timed passes "
            f"after {WARMUP_PASSES} that are not timed. Latency is one request; throughput is requests per second"
        ),
        telemetry=telemetry,
        mla_layer_stats={"model": MLA_LAYER_STATS},
        mla_stage_stats={"model": MLA_STAGE_STATS},
    )
    report.save(args.output)
    print(json.dumps(report.document["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
