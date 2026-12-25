"""Provide performance.py with Faster R-CNN's queued runners, stage threads and Core report."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import numpy as np
import pyneat
from inference import FasterRcnnResnet50FpnV2


@dataclass(frozen=True)
class Throughput:
    """Frames decoded to final boxes in the measured span, its length, and the board telemetry over it."""

    frames: int
    seconds: float
    telemetry: pyneat.Telemetry

    @property
    def fps(self) -> float:
        return self.frames / self.seconds


@contextmanager
def queued_runners(
    detector: FasterRcnnResnet50FpnV2, frame: np.ndarray, *, queue_depth: int, timeout_ms: int
) -> Iterator[tuple[pyneat.ModelRunner, pyneat.Run]]:
    """Open a queued backbone and box head runner, and close both on exit."""
    height, width = frame.shape[:2]

    with ExitStack() as runners:
        image = detector.frame_tensor(frame)
        backbone = detector.build_backbone([image], queue_depth=queue_depth)
        runners.callback(backbone.close)

        # The box head is built from one real backbone output.
        outputs = backbone.run([image], timeout_ms=timeout_ms)
        inputs, _ = detector.box_head_inputs(outputs, width, height)
        box_head = detector.build_box_head(inputs, queue_depth=queue_depth)
        runners.callback(box_head.close)

        # Return the backbone's output buffers before the caller fills its queue.
        del image, outputs, inputs
        yield backbone, box_head


def push(runner: pyneat.ModelRunner | pyneat.Run, inputs: list[pyneat.Tensor], name: str) -> None:
    if not runner.push(inputs):
        raise RuntimeError(f"the {name} rejected a frame")


def drain(
    runner: pyneat.ModelRunner | pyneat.Run, name: str, pushed: dict[str, int], timeout_ms: int
) -> Iterator[list[pyneat.Tensor]]:
    """Each output until the runner's end of stream. Fewer outputs than frames pushed means a stall.

    Core's pull returns no tensors both at end of stream and on a timeout, so the count tells them apart.
    """
    pulled = 0
    while True:
        sample = runner.pull(timeout_ms)
        if sample is None or not sample.tensors:
            break
        pulled += 1
        # Keep no reference while suspended, so the caller's del returns the buffers to the runner.
        tensors = [sample.tensors]
        del sample
        yield tensors.pop()

    if pulled != pushed[name]:
        raise RuntimeError(f"the {name} stalled: {pulled} of {pushed[name]} frames came out within {timeout_ms} ms")


def run_together(*stages: Callable[[], None], runners: tuple[pyneat.ModelRunner | pyneat.Run, ...]) -> None:
    """Run each stage on its own thread. The first failure ends every runner's input, which unblocks a stage
    waiting to push, and is raised once all stages stop. Each stage waits in Core with the GIL released."""
    errors: list[BaseException] = []

    def run(stage: Callable[[], None]) -> None:
        try:
            stage()
        except BaseException as error:  # noqa: BLE001 - release every stage, then rethrow.
            errors.append(error)
            for runner in runners:
                runner.close_input()

    threads = [threading.Thread(target=run, args=(stage,), name=stage.__name__) for stage in stages]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]


def core_report(latencies: list[float], throughput: Throughput) -> pyneat.BenchmarkReport:
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99]) * 1000

    report = pyneat.BenchmarkReport()
    report.latency_ms = float(np.mean(latencies) * 1000)
    report.latency_p50_ms = float(p50)
    report.latency_p95_ms = float(p95)
    report.latency_p99_ms = float(p99)

    report.fps = throughput.fps
    report.throughput_duration_ms = throughput.seconds * 1000
    report.throughput_samples = throughput.frames

    return report
