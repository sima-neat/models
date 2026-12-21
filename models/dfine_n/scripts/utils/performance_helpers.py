"""Provide performance.py with D-FINE Nano's command line, queued runners, stage threads and Core report."""

from __future__ import annotations

import argparse
import random
import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyneat
from inference import DfineN
from model_inputs.frame import letterbox_to_720p, read_rgb


@dataclass(frozen=True)
class Throughput:
    """Frames decoded to final boxes in the measured span, its length, and the board telemetry over it."""

    frames: int
    seconds: float
    telemetry: pyneat.Telemetry

    @property
    def fps(self) -> float:
        return self.frames / self.seconds


def parse_args(argv: list[str] | None, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=path, for each component")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if not args.dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")
    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(values) != 2 or not mpks.get("backbone") or not mpks.get("decoder"):
        raise SystemExit("--mpk must name exactly backbone=<path> and decoder=<path>")

    return {name: Path(path) for name, path in mpks.items()}


def load_inputs(dataset_dir: Path, images_dir: str = "val2017") -> tuple[Path, np.ndarray]:
    """Choose a reproducible image and letterbox it into a 720p frame."""
    images = sorted((dataset_dir / images_dir).glob("*.jpg"))
    if not images:
        raise SystemExit(f"{dataset_dir} has no images under {images_dir}/")

    image = random.Random(0).choice(images)
    frame = letterbox_to_720p(read_rgb(image))

    return image, frame


@contextmanager
def queued_runners(
    detector: DfineN, frame: np.ndarray, *, queue_depth: int, timeout_ms: int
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


def component_inputs(detector: DfineN, frame: np.ndarray, *, timeout_ms: int) -> dict[str, list[pyneat.Tensor]]:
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
    """Core's report format, filled from the timed loops' seconds per frame and throughput."""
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
