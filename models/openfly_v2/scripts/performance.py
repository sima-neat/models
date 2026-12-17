"""Measure how fast the OpenFlyV2 deployment turns a camera frame, the drone's state and an instruction into waypoints.

Usage: PYTHONPATH=tools python performance.py --deployment <deployment folder> --output <directory>

The package ships no recorded requests and no dataset serves this model, so the script generates its requests from a
fixed seed, with the sizes the package's devkit/policy_contract.json declares: flights of consecutive requests, each a
random RGB camera frame of the compiled size, a drone state, the same instruction, fixed initial noise, and from the
second request of a flight on, the waypoints executed since the previous one. One step is one request to
pyneat.VisionLanguageActionModel, from the uint8 frame to the 12 waypoints: the frame's preprocessing, the episode
memory, the vision-language prefix and the action expert. The model's memory is cleared before each flight, as an
application does, outside the timed request.

A request's time follows the instruction rows the profile compiles, not the instruction's length or the content of the
frame: every request runs the whole compiled prefix, so one instruction serves both profiles.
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

# 47 instruction tokens with the package's tokenizer, 53 with the text around it: within the 64 rows of w8a16_it64
# and the 356 of w8a16.
INSTRUCTION = (
    "Climb over the trees and follow the wide road past the tall blue glass tower, then turn left at the second "
    "crossing, fly over the small park with the fountain and land in front of the white building with the red roof."
)
# Four consecutive requests per flight, as the compiler records its episodes, so the memory holds the events of up to
# three earlier requests.
FLIGHTS = 2
REQUESTS_PER_FLIGHT = 4
SEED = 0
# Passes that are not timed: the first loads the graphs onto the MLA and fills the caches.
WARMUP_PASSES = 2
# Enough passes over the generated requests that the latency percentiles rest on 80 requests.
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


def generated_flights(contract: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """FLIGHTS flights of REQUESTS_PER_FLIGHT requests each, drawn from SEED with the contract's sizes and ranges."""
    rng = np.random.default_rng(SEED)
    (camera,) = contract["cameras"]
    frame_shape = (camera["source_height"], camera["source_width"], 3)
    state_range = contract["normalization"]["state"]
    action_range = contract["normalization"]["action"]
    actions = contract["actions"]
    stop_lane = actions["stop"]["lane"]
    flights = []
    for _ in range(FLIGHTS):
        flight = []
        for index in range(REQUESTS_PER_FLIGHT):
            history = None
            if index:
                # The drone flew one straight segment since the previous request: the same step repeated, so the
                # memory closes an event where the segment changes, as in a flight, rather than at every waypoint.
                step = rng.uniform(action_range["min"], action_range["max"])
                # An executed waypoint never stopped the flight.
                step[stop_lane] = 0.0
                history = np.tile(step, (actions["horizon"], 1)).astype(np.float32)
            flight.append({
                "frame": rng.integers(0, 256, frame_shape, dtype=np.uint8),
                "state": rng.uniform(state_range["min"], state_range["max"]).astype(np.float32),
                "noise": rng.standard_normal((actions["horizon"], actions["size"])).astype(np.float32),
                "history": history,
            })
        flights.append(flight)
    return flights


def run_request(model: Any, generated: dict[str, Any]) -> np.ndarray:
    import pyneat

    request = pyneat.ActionRequest()
    request.images = [generated["frame"]]
    request.state = [generated["state"]]
    request.instruction = INSTRUCTION
    request.noise = [generated["noise"]]
    if generated["history"] is not None:
        request.history = [generated["history"]]
    return model.run(request).actions[0].to_numpy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--deployment", type=Path, required=True, help="the build's deployment folder")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args(argv)
    import pyneat

    deployment = args.deployment.resolve(strict=True)
    contract = json.loads((deployment / "devkit" / "policy_contract.json").read_text(encoding="utf-8"))
    flights = generated_flights(contract)
    model = pyneat.VisionLanguageActionModel(str(deployment))
    for _ in range(WARMUP_PASSES):
        for flight in flights:
            model.clear_caches()
            for generated in flight:
                run_request(model, generated)
    monitor = pyneat.TelemetryMonitor()
    latencies = []
    monitor.start()
    started = time.perf_counter()
    try:
        for _ in range(TIMED_PASSES):
            for flight in flights:
                model.clear_caches()
                for generated in flight:
                    step_started = time.perf_counter()
                    run_request(model, generated)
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
    (camera,) = contract["cameras"]
    horizon = contract["actions"]["horizon"]
    report = from_performance(
        benchmark,
        {"model": ModelWithoutExecutionPlan()},
        workload=(
            f"{FLIGHTS} generated flights of {REQUESTS_PER_FLIGHT} requests from seed {SEED}, each a random "
            f"{camera['source_height']}x{camera['source_width']} uint8 RGB camera frame, a "
            f"{contract['state']['size']}-value drone state, one 47-token instruction, fixed initial noise and, after "
            f"a flight's first request, {horizon} executed waypoints of one straight segment, run one after another "
            f"through pyneat.VisionLanguageActionModel to {horizon} waypoints, with the memory cleared before each "
            f"flight, {TIMED_PASSES} timed passes after {WARMUP_PASSES} that are not timed. Latency is one request; "
            "throughput is requests per second"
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
