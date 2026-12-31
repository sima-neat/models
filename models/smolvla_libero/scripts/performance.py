"""Benchmark SmolVLA's whole request and each of its components with Neat Core on a DevKit.

Hand-built Graphs pass BF16 tensors between the components, so each is timed through the runner a request uses.
See docs/getting-started.md for setup and commands.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import SmolvlaLibero
from model_inputs.package import model_package, runtime_directory
from model_report.performance import parse_mpks
from utils.performance_helpers import (
    ModelWithoutExecutionPlan,
    Request,
    Throughput,
    component_inputs,
    core_report,
    synthetic_request,
)

# Speed does not depend on the values. The cameras' frame size is the one LIBERO renders.
IMAGE_SIZE = 256
INSTRUCTION = "put the white mug on the left plate and put the yellow and white mug on the right plate"

# Of whole requests, and of each component alone.
WARMUP_RUNS = 10
MEASURED_RUNS = 200
MIN_DURATION_S = 60


def measure_latency(run: Callable[[], object]) -> list[float]:
    """Seconds per run with nothing else in flight, after the warm-up."""
    for _ in range(WARMUP_RUNS):
        run()

    seconds: list[float] = []
    ends = time.perf_counter() + MIN_DURATION_S
    while len(seconds) < MEASURED_RUNS or time.perf_counter() < ends:
        started = time.perf_counter()
        run()
        seconds.append(time.perf_counter() - started)
    return seconds


def measure_throughput(policy: SmolvlaLibero, request: Request) -> Throughput:
    """Requests per second when vision and the LLM read the next request while this one's actions are denoised."""
    monitor = pyneat.TelemetryMonitor()
    with ThreadPoolExecutor(max_workers=1) as pool:
        upcoming = pool.submit(policy.encode_prefix, *request.inputs)

        def finish_request() -> None:
            nonlocal upcoming
            prefix = upcoming.result()
            upcoming = pool.submit(policy.encode_prefix, *request.inputs)
            policy.denoise_actions(request.noise, prefix)

        for _ in range(WARMUP_RUNS):
            finish_request()

        monitor.start()
        try:
            runs, started = 0, time.perf_counter()
            while runs < MEASURED_RUNS or time.perf_counter() - started < MIN_DURATION_S:
                finish_request()
                runs += 1
            seconds = time.perf_counter() - started
        finally:
            telemetry = monitor.stop()
        upcoming.result()

    return Throughput(runs, seconds, telemetry)


def measure_component(policy: SmolvlaLibero, name: str, inputs: list[pyneat.Tensor]) -> tuple[list[float], Throughput]:
    """One component alone, through the runner a request uses: latency, then the rate with a second run waiting."""
    latencies = measure_latency(lambda: policy.run(name, inputs))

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
    mpks = parse_mpks(args.mpk, SmolvlaLibero.COMPONENTS)
    policy_files = runtime_directory(
        mpks["vision"], args.resources, component="vision", folder="policy", marker="tokenizer.json"
    )
    request = synthetic_request(IMAGE_SIZE, INSTRUCTION)

    # The package stays in place until every measurement that may read its MPKs has finished.
    with model_package("smolvla_libero", mpks, {"policy": policy_files}) as model_package_dir:
        with SmolvlaLibero(model_package_dir) as policy:
            policy.infer(*request.inputs, noise=request.noise)
            latencies = measure_latency(lambda: policy.infer(*request.inputs, noise=request.noise))
            throughput = measure_throughput(policy, request)
            inputs = component_inputs(policy, request)
            alone = {name: measure_component(policy, name, inputs[name]) for name in policy.COMPONENTS}

        # The runners above have closed, so nothing else runs on the MLA.
        models = {name: getattr(policy, name) for name in SmolvlaLibero.COMPONENTS}
        components = {name: component_report(name, model, *alone[name]) for name, model in models.items()}

        benchmark = core_report(latencies, throughput)
        report = model_report.from_performance(
            benchmark,
            reported_models(models),
            workload=(
                f"One request: two generated {IMAGE_SIZE}x{IMAGE_SIZE} RGB images, 8 state values and the instruction "
                f"'{INSTRUCTION}' to 50 actions in robot units. Prepares the text and the state on the CPU, runs "
                f"vision twice, the LLM once and the action expert {SmolvlaLibero.DENOISING_STEPS} times with a CPU "
                "update after each run. Latency is one request at a time. Throughput, in requests per second, reads "
                "the next request while the actions of the current one are denoised. Not timed: loading the package, "
                "reading image files and drawing the noise."
            ),
            telemetry=throughput.telemetry,
            components=components,
        )
        report.save(args.output)
    print(f"{benchmark.fps:.2f} requests/s, latency {benchmark.latency_ms:.1f} ms over {len(latencies)} requests")


if __name__ == "__main__":
    main()
