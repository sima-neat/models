"""Support performance.py for GR00T N1.6 RoboCasa: a repeatable request, the inputs of each component and Core's report.

The timed operations, sample counts, perf_counter() calls and TelemetryMonitor stay in performance.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pyneat
from inference import Gr00t_N1_6_Robocasa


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
    """Stands in for a pyneat.Model in the report, which then gives the reason in the plan's place."""

    def execution_plan(self) -> ModelWithoutExecutionPlan:
        return self

    def to_json(self) -> str:
        reason = "Core exports no execution plan for a component that runs several MLA programs or reads BF16 tensors."
        return json.dumps({"status": "unavailable", "reason": reason})


def synthetic_request(image_size: int, instruction: str) -> Request:
    rng = np.random.default_rng(0)
    model = Gr00t_N1_6_Robocasa
    return Request(
        images=[rng.integers(0, 256, (image_size, image_size, 3), np.uint8) for _ in model.CAMERAS],
        state=np.zeros(model.STATE_VALUES),
        instruction=instruction,
        noise=rng.standard_normal((model.ACTION_HORIZON, model.PADDED_VALUES)),
    )


def component_inputs(policy: Gr00t_N1_6_Robocasa, request: Request) -> dict[str, list[pyneat.Tensor]]:
    """What each component reads in one request, in copies, so that every runner keeps all its output buffers."""

    def run(component: str, inputs: list[pyneat.Tensor]) -> list[pyneat.Tensor]:
        return [policy.tensor(policy.array(tensor)) for tensor in policy.run(component, inputs)]

    frames = list(policy.frame_tensors(request.images))
    text_embeddings, text_mask = policy.text_tensors(request.instruction)
    llm = [text_embeddings, *(run("vision", [frame])[0] for frame in frames), text_mask]
    first_keys_values, *keys_values = run("llm", llm)
    noisy_actions = policy.tensor(request.noise[None])
    step = [policy.state_tensor(request.state), noisy_actions, policy.step_modulation[0]]
    return {"vision": frames[:1], "llm": llm, "action_expert": [*step, first_keys_values, text_mask, *keys_values]}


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
