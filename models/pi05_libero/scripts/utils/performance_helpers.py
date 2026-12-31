"""Support performance.py for π0.5 LIBERO: a repeatable request, the inputs of each component and Core's report.

The timed operations, sample counts, perf_counter() calls and TelemetryMonitor stay in performance.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pyneat
from inference import Pi05Libero


@dataclass(frozen=True)
class Request:
    images: list[np.ndarray]
    state: np.ndarray
    instruction: str
    noise: np.ndarray

    @property
    def inputs(self) -> tuple[list[np.ndarray], np.ndarray, str]:
        return self.images, self.state, self.instruction


@dataclass(frozen=True)
class Throughput:
    """The runs that finished in the measured span, its length and the board telemetry sampled over it."""

    runs: int
    seconds: float
    telemetry: pyneat.Telemetry

    @property
    def rate(self) -> float:
        return self.runs / self.seconds


class ModelWithoutExecutionPlan:
    """Stands in for the pyneat.Model of a component that runs in a graph of its own, when the report asks for its
    execution plan."""

    def execution_plan(self) -> ModelWithoutExecutionPlan:
        return self

    def to_json(self) -> str:
        reason = "Core exports no execution plan for the graph that hands BF16 tensors to this component."
        return json.dumps({"status": "unavailable", "reason": reason})


def synthetic_request(image_size: int, instruction: str) -> Request:
    rng = np.random.default_rng(0)
    return Request(
        images=[rng.integers(0, 256, (image_size, image_size, 3), np.uint8) for _ in range(Pi05Libero.CAMERAS)],
        state=np.zeros(Pi05Libero.STATE_SIZE),
        instruction=instruction,
        noise=rng.standard_normal((Pi05Libero.ACTION_HORIZON, Pi05Libero.PADDED_ACTION_SIZE)),
    )


def component_inputs(policy: Pi05Libero, request: Request, component: str) -> list[pyneat.Tensor]:
    """What one component reads in a request. The outputs of the components before it stay in the buffers they wrote."""
    if component == "vision":
        return policy.frame_tensors(request.images)[:1]
    if component == "llm":
        image_tokens = [policy.run("vision", [frame])[0] for frame in policy.frame_tensors(request.images)]
        prompt_embeddings, prefix_padding, _ = policy.text_tensors(request.state, request.instruction)
        return [*image_tokens, prompt_embeddings, prefix_padding]
    noisy_actions = policy.tensor(request.noise.reshape(1, 1, *request.noise.shape))
    return [noisy_actions, policy.time_modulation[0], *policy.encode_prefix(*request.inputs)]


def core_report(latencies: list[float], throughput: Throughput) -> pyneat.BenchmarkReport:
    report = pyneat.BenchmarkReport()
    report.latency_ms = float(np.mean(latencies) * 1000)
    report.latency_p50_ms, report.latency_p95_ms, report.latency_p99_ms = (
        float(value * 1000) for value in np.percentile(latencies, (50, 95, 99))
    )
    report.fps = throughput.rate
    report.throughput_duration_ms = throughput.seconds * 1000
    report.throughput_samples = throughput.runs
    return report
