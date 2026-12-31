"""Support performance.py for OpenFlyV2: a repeatable flight, what each component reads in it, and Core's report.

The timed operations, sample counts, perf_counter() calls and TelemetryMonitor stay in performance.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pyneat
from inference import Flight, OpenflyV2


class SyntheticFlight:
    """One flight of random frames and waypoints that ends an event at least every fourth step."""

    def __init__(self, policy: OpenflyV2, frame_size: tuple[int, int], instruction: str) -> None:
        rng = np.random.default_rng(0)
        self.policy, self.flight, self.instruction = policy, Flight(), instruction
        self.frame = rng.integers(0, 256, (*frame_size, 3), np.uint8)
        self.state = np.zeros(policy.STATE_VALUES)
        self.noise = rng.standard_normal((policy.ACTION_HORIZON, policy.ACTION_VALUES), np.float32)
        self.flown = rng.uniform(*policy.action_range, self.noise.shape).astype(np.float32)

    def request(self) -> None:
        inputs = self.frame, self.state, self.instruction, self.flight
        self.policy.infer(*inputs, flown_waypoints=self.flown, noise=self.noise)

    def component_inputs(self) -> dict[str, list[pyneat.Tensor]]:
        """What each component reads in one request, in copies, so that every runner keeps all its output buffers."""
        policy = self.policy
        state = policy.state_tensor(self.state)
        text = policy.text_embeddings(policy.PROMPT.format(self.instruction), policy.INSTRUCTION_TOKENS)
        prefix = policy.encode_prefix(self.flight, state, text)
        keys, values = (policy.tensor(policy.bf16_bits(tensor)) for tensor in (prefix.keys, prefix.values))
        noisy_actions = policy.tensor(self.noise[None, None])
        return {
            "vision": [policy.frame_tensor(self.frame)],
            "llm": policy.llm_inputs(self.flight, state, text),
            "action_expert": [state, noisy_actions, prefix.action_rotary, keys, prefix.mask, values],
        }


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
