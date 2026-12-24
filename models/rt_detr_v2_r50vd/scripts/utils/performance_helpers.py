"""Provide performance.py with RT-DETRv2 R50vd's queued runners, stage threads and Core report."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import numpy as np
import pyneat
from inference import RtDetrV2R50vd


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
    detector: RtDetrV2R50vd, frame: np.ndarray, *, queue_depth: int, timeout_ms: int
) -> Iterator[tuple[pyneat.ModelRunner, pyneat.ModelRunner]]:
    """Open a queued backbone and decoder runner, and close both on exit."""
    options = pyneat.RunOptions()
    options.queue_depth = queue_depth
    options.output_memory = pyneat.OutputMemory.ZeroCopy

    with ExitStack() as runners:
        image = detector.frame_tensor(frame)
        backbone = detector.backbone.build([image], run_options=options)
        runners.callback(backbone.close)

        # The decoder is built from one real backbone output.
        outputs = backbone.run([image], timeout_ms=timeout_ms)
        decoder = detector.decoder.build(detector.decoder_inputs(outputs), run_options=options)
        runners.callback(decoder.close)

        # Return the backbone's output buffers before the caller fills its queue.
        del image, outputs
        yield backbone, decoder


def component_inputs(detector: RtDetrV2R50vd, frame: np.ndarray, *, timeout_ms: int) -> dict[str, list[pyneat.Tensor]]:
    """Capture real backbone and decoder inputs for isolated component benchmarks.

    Copying each decoder tensor with its layout strips backbone image-geometry metadata that
    BoxDecodeType.DetrFocal otherwise rejects as mismatched across decoder inputs.
    """
    options = pyneat.RunOptions()
    options.output_memory = pyneat.OutputMemory.ZeroCopy

    image = detector.frame_tensor(frame)
    backbone = detector.backbone.build([image], run_options=options)
    try:
        outputs = backbone.run([image], timeout_ms=timeout_ms)
        raw_decoder = detector.decoder_inputs(outputs)
        decoder_inputs = [
            pyneat.Tensor.from_numpy(tensor.to_numpy(copy=True), copy=True, layout=tensor.layout)
            for tensor in raw_decoder
        ]
    finally:
        backbone.close()

    return {"backbone": [image], "decoder": decoder_inputs}


def push(runner: pyneat.ModelRunner, inputs: list[pyneat.Tensor], name: str) -> None:
    if not runner.push(inputs):
        raise RuntimeError(f"the {name} rejected a frame")


def drain(
    runner: pyneat.ModelRunner, name: str, pushed: dict[str, int], timeout_ms: int
) -> Iterator[list[pyneat.Tensor]]:
    """Each output until the runner's end of stream. Fewer outputs than frames pushed means a stall.

    Core's pull returns no tensors both at end of stream and on a timeout, so the count tells them apart.
    """
    pulled = 0
    while True:
        sample = runner.pull(timeout_ms)
        if sample is None or not sample.tensors:
            break
        tensors = sample.tensors
        pulled += 1
        yield tensors
        # Release both references before waiting for the next frame.
        del tensors, sample
    if pulled != pushed[name]:
        raise RuntimeError(f"the {name} stalled: {pulled} of {pushed[name]} frames came out within {timeout_ms} ms")


def run_together(*stages: Callable[[], None], runners: tuple[pyneat.ModelRunner, ...]) -> None:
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
