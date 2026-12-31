"""Benchmark π0.5 LIBERO's whole request and each of its components with Neat Core on a DevKit.

Core exports no execution plan for the graphs that hand BF16 tensors to the LLM and the action expert.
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
from inference import Pi05Libero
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

# The networks take the same time for every request, because all inputs are padded to fixed sizes.
IMAGE_SIZE = 256
INSTRUCTION = "open the top drawer and put the bowl inside"

# Of whole requests, and of each component alone.
WARMUP_RUNS = 10
MEASURED_RUNS = 200
MIN_DURATION_S = 60
# The components inference.py runs in a graph of its own.
GRAPH_COMPONENTS = ("llm", "action_expert")
COMPONENT_INPUTS = {
    "vision": f"one generated {IMAGE_SIZE}x{IMAGE_SIZE} RGB image, which Neat resizes and normalizes",
    "llm": "the tensors of one request, already in BF16",
    "action_expert": "the tensors of a request's first denoising step, already in BF16",
}
# Neat takes at most 16 separate buffers per run. Model.benchmark gives each input it generates a buffer of its own, and
# the action expert has 22 inputs. In a request, 18 of them share the buffer the LLM wrote.
MLA_STATS_UNAVAILABLE = "unavailable: Model.benchmark does not run a model with 22 inputs"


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


def measure_throughput(policy: Pi05Libero, request: Request) -> Throughput:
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


def measure_component(policy: Pi05Libero, name: str, inputs: list[pyneat.Tensor]) -> tuple[list[float], Throughput]:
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
    layer_stats, stage_stats = mla_stats(name, model)
    return model_report.from_performance(
        core_report(latencies, throughput),
        reported_models({name: model}),
        workload=(
            f"{name} alone, on {COMPONENT_INPUTS[name]}, through the runner a request uses. Latency is one run at a "
            "time. Throughput keeps a second run waiting. Any MLA times come from a separate run on inputs that Core "
            "generates."
        ),
        telemetry=throughput.telemetry,
        mla_layer_stats={name: layer_stats},
        mla_stage_stats={name: stage_stats},
    )


def mla_stats(name: str, model: pyneat.Model) -> tuple[dict, dict]:
    """The MLA's time per layer and per stage. Core builds its own runner, so nothing else may run on the MLA."""
    if name == "action_expert":
        return {"status": MLA_STATS_UNAVAILABLE, "layers": []}, {"status": MLA_STATS_UNAVAILABLE, "stages": []}

    options = pyneat.BenchmarkOptions()
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    report = model_report.from_performance(model.benchmark(options), reported_models({name: model}), workload=name)
    component = report.document["components"][name]
    return component["mla_layer_stats"], component["mla_stage_stats"]


def reported_models(models: dict[str, pyneat.Model]) -> dict[str, pyneat.Model | ModelWithoutExecutionPlan]:
    """Core exports no execution plan for the graphs that inference.py builds itself."""
    return {name: ModelWithoutExecutionPlan() if name in GRAPH_COMPONENTS else model for name, model in models.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="<component>=<compiled archive>")
    parser.add_argument("--resources", type=Path, help="directory holding the package's policy folder")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args(argv)
    mpks = parse_mpks(args.mpk, Pi05Libero.COMPONENTS)
    policy_files = runtime_directory(
        mpks["vision"], args.resources, component="vision", folder="policy", marker="normalization.npz"
    )
    request = synthetic_request(IMAGE_SIZE, INSTRUCTION)

    # The package stays in place until every measurement that may read its MPKs has finished.
    with model_package("pi05_libero", mpks, {"policy": policy_files}) as model_package_dir:
        with Pi05Libero(model_package_dir) as policy:
            policy.infer(*request.inputs, noise=request.noise)
            latencies = measure_latency(lambda: policy.infer(*request.inputs, noise=request.noise))
            throughput = measure_throughput(policy, request)
            alone = {
                name: measure_component(policy, name, component_inputs(policy, request, name))
                for name in Pi05Libero.COMPONENTS
            }

        # The runners above have closed, so nothing else runs on the MLA.
        models = {name: getattr(policy, name) for name in Pi05Libero.COMPONENTS}
        components = {name: component_report(name, model, *alone[name]) for name, model in models.items()}

        benchmark = core_report(latencies, throughput)
        report = model_report.from_performance(
            benchmark,
            reported_models(models),
            workload=(
                f"One request: two generated {IMAGE_SIZE}x{IMAGE_SIZE} RGB images, 8 state values and the instruction "
                f"'{INSTRUCTION}' to 50 actions. Neat resizes and normalizes the images, the CPU writes the prompt, "
                f"then vision runs twice, the LLM once and the action expert {len(policy.time_modulation)} times with "
                "a CPU update after each run. Latency is one request at a time. Throughput, in requests per second, "
                "runs vision and the LLM on the next request while the actions of the current one are denoised. Not "
                "timed: loading the package, reading image files and drawing the noise."
            ),
            telemetry=throughput.telemetry,
            components=components,
        )
        report.save(args.output)
    print(f"{benchmark.fps:.2f} requests/s; latency {benchmark.latency_ms:.1f} ms over {len(latencies)} requests")


if __name__ == "__main__":
    main()
