"""EfficientSAM ViT-T's performance support: the command line, the fixed scene, queued runners, stage threads and
Core's report."""

from __future__ import annotations

import argparse
import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyneat
from inference import EfficientsamVitT
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH


@dataclass(frozen=True)
class Throughput:
    """The measured span of the throughput pass: the frames turned into masks, how long they took, and the board
    telemetry sampled over the same span."""

    frames: int
    seconds: float
    telemetry: pyneat.Telemetry

    @property
    def fps(self) -> float:
        return self.frames / self.seconds


def parse_args(argv: list[str] | None, description: str) -> argparse.Namespace:
    """The model declares no accuracy dataset, so the command takes none."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="<component>=<compiled archive>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    # The benchmark runner passes the package's resources, here only the license. The benchmark reads none of them.
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")

    return parser.parse_args(argv)


def scene(box: tuple[float, float, float, float]) -> np.ndarray:
    """A fixed 1280x720 RGB frame: sky above a field, seeded soft shapes and mild noise, and one solid object inside
    box (x0, y0, x1, y1) for a prompt to mark."""
    rng = np.random.default_rng(0)
    rows = np.linspace(0.0, 1.0, FRAME_HEIGHT, dtype=np.float32)[:, None, None]
    sky = np.asarray([120, 170, 230], np.float32) * (1.0 - 0.35 * rows)
    field = np.asarray([70, 130, 60], np.float32) * (1.25 - 0.5 * rows)
    frame = np.where(rows < 0.55, sky, field) * np.ones((1, FRAME_WIDTH, 1), np.float32)

    ys, xs = np.mgrid[0:FRAME_HEIGHT, 0:FRAME_WIDTH].astype(np.float32)
    for _ in range(10):
        x, y = rng.uniform(0, FRAME_WIDTH), rng.uniform(0, FRAME_HEIGHT)
        radius, colour = rng.uniform(30, 120), rng.uniform(20, 235, 3).astype(np.float32)
        weight = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * radius**2))[..., None]
        frame = frame * (1 - weight) + colour * weight

    frame[object_mask(box)] = np.asarray([200, 60, 40], np.float32)
    frame += rng.normal(0.0, 3.0, frame.shape).astype(np.float32)

    return np.clip(frame, 0, 255).astype(np.uint8)


def object_mask(box: tuple[float, float, float, float]) -> np.ndarray:
    """The pixels of the scene's object: an ellipse 20 pixels inside box."""
    ys, xs = np.mgrid[0:FRAME_HEIGHT, 0:FRAME_WIDTH].astype(np.float32)
    x0, y0, x1, y1 = box
    return (
        ((xs - (x0 + x1) / 2) / ((x1 - x0) / 2 - 20)) ** 2 + ((ys - (y0 + y1) / 2) / ((y1 - y0) / 2 - 20)) ** 2
    ) <= 1


@contextmanager
def queued_runners(
    model: EfficientsamVitT, frame: np.ndarray, prompt: np.ndarray, *, queue_depth: int, timeout_ms: int
) -> Iterator[tuple[pyneat.ModelRunner, pyneat.ModelRunner]]:
    """Open a queued image encoder and prompt decoder runner, and close both on exit."""
    options = pyneat.RunOptions()
    options.queue_depth = queue_depth
    options.overflow_policy = pyneat.OverflowPolicy.Block

    with ExitStack() as runners:
        image = model.frame_tensor(frame)
        image_encoder = model.image_encoder.build([image], run_options=options)
        runners.callback(image_encoder.close)

        # The decoder is built from one real embedding.
        encoded = image_encoder.run([image], timeout_ms=timeout_ms)
        prompt_decoder = model.prompt_decoder.build(model.decoder_inputs(encoded, prompt), run_options=options)
        runners.callback(prompt_decoder.close)

        # Return the encoder's output buffer before the caller fills its queue.
        del image, encoded
        yield image_encoder, prompt_decoder


def component_inputs(
    model: EfficientsamVitT, frame: np.ndarray, prompt: np.ndarray, *, timeout_ms: int
) -> dict[str, list[pyneat.Tensor]]:
    """Capture real image encoder and prompt decoder inputs for isolated component benchmarks. The decoder's are the
    copies decoder_inputs makes in EV74 memory, so they outlive the encoder's runner."""
    image = model.frame_tensor(frame)
    image_encoder = model.image_encoder.build([image])
    try:
        encoded = image_encoder.run([image], timeout_ms=timeout_ms)
        decoder_inputs = model.decoder_inputs(encoded, prompt)
    finally:
        image_encoder.close()

    return {"image_encoder": [image], "prompt_decoder": decoder_inputs}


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

        pulled += 1
        yield sample.tensors
        # Return the outputs to the runner before waiting for the next frame.
        del sample

    if pulled != pushed[name]:
        raise RuntimeError(f"the {name} stalled: {pulled} of {pushed[name]} frames came out within {timeout_ms} ms")


def run_together(*stages: Callable[[], None], runners: tuple[pyneat.ModelRunner, ...]) -> None:
    """Run each stage on its own thread. The first failure ends every runner's input, which unblocks a stage
    waiting to push, and is raised once all stages stop. Each stage waits in Core with the GIL released."""
    errors: list[BaseException] = []

    def run(stage: Callable[[], None]) -> None:
        try:
            stage()
        except BaseException as error:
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
    p50, p95, p99 = (float(np.percentile(latencies, percent) * 1000) for percent in (50, 95, 99))

    report = pyneat.BenchmarkReport()
    report.latency_ms = float(np.mean(latencies) * 1000)
    report.latency_p50_ms = p50
    report.latency_p95_ms = p95
    report.latency_p99_ms = p99

    report.fps = throughput.fps
    report.throughput_duration_ms = throughput.seconds * 1000
    report.throughput_samples = throughput.frames

    return report
