"""Support performance.py for SmolVLA: a repeatable request, what each component reads in it, and Core's report."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pyneat
from inference import SmolvlaLibero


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
        reason = "Core exports no execution plan for the graph that hands BF16 tensors to this component."
        return json.dumps({"status": "unavailable", "reason": reason})


def synthetic_request(image_size: int, instruction: str) -> Request:
    rng = np.random.default_rng(0)
    return Request(
        images=[rng.integers(0, 256, (image_size, image_size, 3), np.uint8) for _ in range(SmolvlaLibero.CAMERAS)],
        state=rng.random(SmolvlaLibero.STATE_VALUES, np.float32),
        instruction=instruction,
        noise=rng.standard_normal((SmolvlaLibero.ACTION_HORIZON, SmolvlaLibero.PADDED_VALUES), np.float32),
    )


def component_inputs(policy: SmolvlaLibero, request: Request) -> dict[str, list[pyneat.Tensor]]:
    """What each component reads in one request, in copies, so that every runner keeps all its output buffers."""

    def copies(tensors: list[pyneat.Tensor]) -> list[pyneat.Tensor]:
        return [policy.tensor(policy.array(tensor)) for tensor in tensors]

    frames = policy.frame_tensors(request.images)
    image_tokens = [copies(policy.run("vision", [frame]))[0] for frame in frames]
    instruction_embeddings, prefix_rotary, prefix_mask, action_rotary = policy.text_tensors(request.instruction)
    state = policy.state_tensor(request.state)
    llm = [*image_tokens, instruction_embeddings, state, prefix_rotary, prefix_mask]
    prefix_keys, prefix_values = copies(policy.run("llm", llm))
    noisy_actions = policy.tensor(request.noise[None])
    return {
        "vision": frames[:1],
        "llm": llm,
        "action_expert": [
            noisy_actions,
            policy.time_embeddings[0],
            action_rotary,
            prefix_keys,
            prefix_mask,
            prefix_values,
        ],
    }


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
