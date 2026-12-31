"""Benchmark GR00T N1.6 RoboCasa's whole request and each of its components with Neat Core on a DevKit.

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
from inference import Gr00t_N1_6_Robocasa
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

# A request takes the same time for every image of this size, state and instruction, because the components read fixed
# sizes.
CAMERA_IMAGE_SIZE = 256
INSTRUCTION = "pick the apple from the counter and place it in the cabinet"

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


def measure_throughput(policy: Gr00t_N1_6_Robocasa, request: Request) -> Throughput:
    """Requests per second when vision and the LLM read the next request while this one's actions are denoised."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        upcoming = pool.submit(policy.encode_prefix, *request.inputs)

        def finish_request() -> None:
            nonlocal upcoming
            prefix = upcoming.result()
            upcoming = pool.submit(policy.encode_prefix, *request.inputs)
            policy.denoise_actions(request.noise, prefix)

        for _ in range(WARMUP_RUNS):
            finish_request()
        throughput = measure_rate(finish_request)
        upcoming.result()
    return throughput


def measure_component(
    policy: Gr00t_N1_6_Robocasa, name: str, inputs: list[pyneat.Tensor]
) -> tuple[list[float], Throughput]:
    """One component alone, through the runner a request uses: latency, then the rate with a second run waiting."""
    latencies = measure_latency(lambda: policy.run(name, inputs))

    policy.push(name, inputs)
    throughput = measure_rate(lambda: policy.run(name, inputs))
    policy.pull(name)

    model_report.log(f"{name} alone: {throughput.rate:.1f} runs/s, mean latency {np.mean(latencies) * 1000:.2f} ms")
    return latencies, throughput


def measure_rate(run: Callable[[], object]) -> Throughput:
    """How often run finishes, with the board telemetry of the same span."""
    monitor = pyneat.TelemetryMonitor()
    monitor.start()
    try:
        runs, started = 0, time.perf_counter()
        while runs < MEASURED_RUNS or time.perf_counter() - started < MIN_DURATION_S:
            run()
            runs += 1
        seconds = time.perf_counter() - started
    finally:
        telemetry = monitor.stop()
    return Throughput(runs, seconds, telemetry)


def component_report(
    name: str, model: pyneat.Model, latencies: list[float], throughput: Throughput
) -> model_report.Report:
    """Core measures the MLA in a runner of its own, so nothing else may run on it."""
    options = pyneat.BenchmarkOptions()
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    models = {name: ModelWithoutExecutionPlan()}
    mla = model_report.from_performance(model.benchmark(options), models, workload=name).document["components"][name]

    return model_report.from_performance(
        core_report(latencies, throughput),
        models,
        workload=(
            f"{name} alone, on the tensors of a whole request, in the runner a request uses. Latency is one run at a "
            "time. Throughput keeps a second run waiting. Core measured the MLA's times in a separate run on "
            "synthetic inputs. Not timed: the CPU steps that prepare its inputs."
        ),
        telemetry=throughput.telemetry,
        mla_layer_stats={name: mla["mla_layer_stats"]},
        mla_stage_stats={name: mla["mla_stage_stats"]},
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="<component>=<compiled archive>")
    parser.add_argument("--resources", type=Path, help="directory holding the package's policy folder")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args(argv)
    mpks = parse_mpks(args.mpk, Gr00t_N1_6_Robocasa.COMPONENTS)
    policy_files = runtime_directory(
        mpks["vision"], args.resources, component="vision", folder="policy", marker="normalization.npz"
    )
    request = synthetic_request(CAMERA_IMAGE_SIZE, INSTRUCTION)

    # The package stays in place until every measurement that may read its MPKs has finished.
    with model_package("gr00t_n1_6_robocasa", mpks, {"policy": policy_files}) as model_package_dir:
        with Gr00t_N1_6_Robocasa(model_package_dir) as policy:
            policy.infer(*request.inputs, noise=request.noise)
            latencies = measure_latency(lambda: policy.infer(*request.inputs, noise=request.noise))
            throughput = measure_throughput(policy, request)
            inputs = component_inputs(policy, request)
            alone = {name: measure_component(policy, name, inputs[name]) for name in policy.COMPONENTS}

        # The policy's runners have closed, so nothing else runs on the MLA.
        components = {name: component_report(name, getattr(policy, name), *alone[name]) for name in alone}

        benchmark = core_report(latencies, throughput)
        report = model_report.from_performance(
            benchmark,
            dict.fromkeys(components, ModelWithoutExecutionPlan()),
            workload=(
                f"One request: three generated {CAMERA_IMAGE_SIZE}x{CAMERA_IMAGE_SIZE} RGB images, "
                f"{policy.STATE_VALUES} state values and the instruction '{INSTRUCTION}' to {policy.ROBOT_ACTIONS} "
                "actions. Resizes the images and looks up the prompt's embeddings on the CPU, then runs vision three "
                f"times, the LLM once and the action expert {len(policy.step_modulation)} times with a CPU update "
                "after each run. Latency is one request at a time. Throughput, in requests per second, runs vision "
                "and the LLM on the next request while the actions of the current one are denoised. Not timed: "
                "loading the package, reading image files and drawing the noise."
            ),
            telemetry=throughput.telemetry,
            components=components,
        )
        report.save(args.output)
    print(f"{benchmark.fps:.2f} requests/s; latency {benchmark.latency_ms:.1f} ms over {len(latencies)} requests")


if __name__ == "__main__":
    main()
