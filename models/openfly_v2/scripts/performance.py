"""Benchmark OpenFlyV2's whole request and each of its components with Neat Core on a DevKit.

Hand-built Graphs pass BF16 tensors between the components, so each is timed through the runner a request uses.
See docs/getting-started.md for setup and commands.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import Flight, OpenflyV2
from model_inputs.package import model_package, runtime_directory
from model_report.performance import parse_mpks
from utils.performance_helpers import ModelWithoutExecutionPlan, SyntheticFlight, Throughput, core_report

# A request takes the same time for every image, state and instruction, because all inputs have fixed sizes.
FRAME_SIZE = (1080, 1920)
INSTRUCTION = "Fly forward past the red car, turn left at the crossing and stop above the white tower."

# Of whole requests, and of each component alone. After five requests of a flight whose waypoints always change, its
# memory holds all 12 events.
WARMUP_RUNS = 20
MEASURED_RUNS = 200
MIN_DURATION_S = 60


def measure_latency(run: Callable[[], object]) -> tuple[list[float], Throughput]:
    """Seconds per run with nothing else in flight, after the warm-up, and board telemetry."""
    for _ in range(WARMUP_RUNS):
        run()

    latencies: list[float] = []
    monitor = pyneat.TelemetryMonitor()
    monitor.start()
    try:
        started = time.perf_counter()
        while len(latencies) < MEASURED_RUNS or time.perf_counter() - started < MIN_DURATION_S:
            run_started = time.perf_counter()
            run()
            latencies.append(time.perf_counter() - run_started)
        seconds = time.perf_counter() - started
    finally:
        telemetry = monitor.stop()
    return latencies, Throughput(len(latencies), seconds, telemetry)


def measure_component(policy: OpenflyV2, name: str, inputs: list[pyneat.Tensor]) -> tuple[list[float], Throughput]:
    """One component alone, through the runner a request uses: latency, then the rate with a second run waiting."""
    latencies, _ = measure_latency(lambda: policy.run(name, inputs))

    monitor = pyneat.TelemetryMonitor()
    policy.push(name, inputs)
    monitor.start()
    try:
        runs, started = 0, time.perf_counter()
        while runs < MEASURED_RUNS or time.perf_counter() - started < MIN_DURATION_S:
            policy.push(name, inputs)
            policy.pull(name)
            runs += 1
        seconds = time.perf_counter() - started
    finally:
        telemetry = monitor.stop()
    policy.pull(name)

    throughput = Throughput(runs, seconds, telemetry)
    model_report.log(f"{name} alone: {throughput.rate:.1f} runs/s, mean latency {np.mean(latencies) * 1000:.2f} ms")
    return latencies, throughput


def component_report(
    name: str, model: pyneat.Model, latencies: list[float], throughput: Throughput
) -> model_report.Report:
    """Core builds its own runner for the MLA times, so nothing else may run on the MLA."""
    options = pyneat.BenchmarkOptions()
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    models = reported_models({name: model})
    mla = model_report.from_performance(model.benchmark(options), models, workload=name).document["components"][name]

    return model_report.from_performance(
        core_report(latencies, throughput),
        models,
        workload=(
            f"{name} alone, on the tensors of a whole request, through the runner a request uses. Latency is one run "
            "at a time. Throughput keeps a second run waiting. Core measured the MLA times in a separate run."
        ),
        telemetry=throughput.telemetry,
        mla_layer_stats={name: mla["mla_layer_stats"]},
        mla_stage_stats={name: mla["mla_stage_stats"]},
    )


def reported_models(models: dict[str, pyneat.Model]) -> dict[str, pyneat.Model | ModelWithoutExecutionPlan]:
    """Core exports no execution plan for the graphs that inference.py builds itself."""
    return {name: model if name == "vision" else ModelWithoutExecutionPlan() for name, model in models.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="<component>=<compiled archive>")
    parser.add_argument("--resources", type=Path, help="directory holding the package's policy folder")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args(argv)
    mpks = parse_mpks(args.mpk, OpenflyV2.COMPONENTS)
    policy_files = runtime_directory(
        mpks["vision"], args.resources, component="vision", folder="policy", marker="normalization.npz"
    )

    # The package stays in place until every measurement that may read its MPKs has finished.
    with model_package("openfly_v2", mpks, {"policy": policy_files}) as model_package_dir:
        with OpenflyV2(model_package_dir) as policy:
            flight = SyntheticFlight(policy, FRAME_SIZE, INSTRUCTION)
            latencies, throughput = measure_latency(flight.request)
            inputs = flight.component_inputs()
            alone = {name: measure_component(policy, name, inputs[name]) for name in policy.COMPONENTS}

        # The runners above have closed, so nothing else runs on the MLA.
        models = {name: getattr(policy, name) for name in policy.COMPONENTS}
        components = {name: component_report(name, model, *alone[name]) for name, model in models.items()}

        benchmark = core_report(latencies, throughput)
        height, width = FRAME_SIZE
        report = model_report.from_performance(
            benchmark,
            reported_models(models),
            workload=(
                f"One request of a flight with {Flight.EVENTS} events in memory: a generated {width}x{height} RGB "
                "frame, the drone's position and an instruction to 12 waypoints. Resizes the frame, prepares the "
                "text, the memory and the starting waypoints on the CPU, and runs vision, the LLM and the action "
                "expert once each. Requests run one at a time, because each needs the waypoints flown since the "
                "last. Not timed: loading the package, reading image files and drawing the noise."
            ),
            telemetry=throughput.telemetry,
            components=components,
        )
        report.save(args.output)
    print(f"{benchmark.fps:.2f} requests/s, latency {benchmark.latency_ms:.1f} ms over {len(latencies)} requests")


if __name__ == "__main__":
    main()
