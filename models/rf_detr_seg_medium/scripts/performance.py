r"""Benchmark RF-DETR Seg Medium with Neat Core and save its report.

The script times the whole model on one seeded COCO image, prepared as a float32 432x432x3 tensor: input quantization
and the backbone, the top 200 proposals on the CPU, and the decoder up to its mask logits, each stage working on a
different frame at the same time. Image decoding, CPU resize and normalization, final CPU box decoding and bilinear mask
resizing are not timed, and the script prints the mean CPU transform time separately. Each component is then measured
alone with Core's benchmark, the backbone on the same prepared tensor and the decoder on Core's synthetic inputs.

Set up the DevKit shell as in step 7 of docs/getting-started.md, with requirements-performance.txt installed.
Run from /media/nvme/neat-tests/rf_detr_seg_medium.

    build=build/rf_detr_seg_medium/w8a16_w16a16
    ~/pyneat/bin/python models/rf_detr_seg_medium/scripts/performance.py \
        --mpk backbone=$build/backbone/rf_detr_seg_medium_w8a16_w16a16_backbone_mpk.tar.gz \
        --mpk decoder=$build/decoder/rf_detr_seg_medium_w8a16_w16a16_decoder_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json for the whole model and
backbone-benchmark-report.json and decoder-benchmark-report.json beside it. For another build profile, replace
w8a16_w16a16 in the paths.
"""

# Copied from models/rf_detr_seg_nano/scripts/performance.py

from __future__ import annotations

import argparse
import random
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import RfDetrSegMedium
from model_inputs.frame import read_rgb
from model_inputs.package import model_package

IMAGE_SIZE = RfDetrSegMedium.IMAGE_SIZE
QUERY_COUNT = RfDetrSegMedium.QUERY_COUNT
# Frames each runner keeps in flight in the timed passes; deeper queues add latency without adding throughput.
QUEUE_DEPTH = 4
WARMUP_FRAMES = 100
MEASURED_FRAMES = 1_000
# Core's runs of each component alone, after the whole model, measure as many samples as a single-component benchmark.
COMPONENT_SAMPLES = 1_000
MIN_DURATION_S = 60
TIMEOUT_MS = 10_000
IMAGES = "val2017"
# Enough calls for a stable mean of a step that takes milliseconds.
TRANSFORM_RUNS = 100


def percentile_ms(seconds: list[float], percentile: float) -> float:
    return float(np.percentile(seconds, percentile) * 1000)


def transform_ms(image: np.ndarray) -> float:
    """Mean CPU time of the accuracy transform on one image, which the measurement excludes."""
    started = time.perf_counter()
    for _ in range(TRANSFORM_RUNS):
        RfDetrSegMedium.prepare_image(image)

    return (time.perf_counter() - started) * 1000 / TRANSFORM_RUNS


def measure_component(
    name: str, model: pyneat.Model, inputs: list[pyneat.Tensor] | None = None
) -> model_report.Report:
    """One component on its own, after the whole model: Core's benchmark of the Model the whole model ran, with its
    options, on the given inputs when supplied and on Core's synthetic inputs otherwise, giving its latency,
    throughput, power and MLA stats. These never enter the whole model's numbers."""
    options = pyneat.BenchmarkOptions()
    source = "Core's synthetic inputs"
    if inputs is not None:
        options.inputs = inputs
        source = f"the prepared float32 {IMAGE_SIZE}x{IMAGE_SIZE}x3 tensor"
    options.num_samples = COMPONENT_SAMPLES
    options.min_duration_ms = MIN_DURATION_S * 1000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True

    model_report.log(f"measuring {name} alone")
    benchmark = model.benchmark(options)
    model_report.log(f"{name} alone: {benchmark.fps:.1f} inferences/s, mean latency {benchmark.latency_ms:.2f} ms")

    return model_report.from_performance(
        benchmark,
        {name: model},
        workload=f"{name} alone: {source} through the options the whole model loads it with, without "
        "the CPU work between components",
    )


def build_runners(
    models: dict[str, pyneat.Model], image: pyneat.Tensor, runners: ExitStack
) -> tuple[pyneat.ModelRunner, pyneat.ModelRunner]:
    """A runner for each model. The decoder's is built from one real backbone output."""
    run_options = pyneat.RunOptions()
    run_options.queue_depth = QUEUE_DEPTH

    backbone = models["backbone"].build([image], run_options=run_options)
    runners.callback(backbone.close)

    outputs = backbone.run([image], timeout_ms=TIMEOUT_MS)
    decoder = models["decoder"].build(RfDetrSegMedium.decoder_inputs(outputs), run_options=run_options)
    runners.callback(decoder.close)

    return backbone, decoder


def infer_one(backbone: pyneat.ModelRunner, decoder: pyneat.ModelRunner, image: pyneat.Tensor) -> None:
    outputs = backbone.run([image], timeout_ms=TIMEOUT_MS)
    decoder.run(RfDetrSegMedium.decoder_inputs(outputs), timeout_ms=TIMEOUT_MS)


def measure_latency(backbone: pyneat.ModelRunner, decoder: pyneat.ModelRunner, image: pyneat.Tensor) -> list[float]:
    """Seconds per frame through all three stages with nothing else in flight, after the warm-up."""
    for _ in range(WARMUP_FRAMES):
        infer_one(backbone, decoder, image)

    seconds: list[float] = []
    ends = time.perf_counter() + MIN_DURATION_S
    while len(seconds) < MEASURED_FRAMES or time.perf_counter() < ends:
        started = time.perf_counter()
        infer_one(backbone, decoder, image)
        seconds.append(time.perf_counter() - started)

    return seconds


@dataclass(frozen=True)
class Throughput:
    """The measured span of the throughput pass: the frames the decoder output, how long they took, and the
    board telemetry sampled over the same span."""

    frames: int
    seconds: float
    telemetry: pyneat.Telemetry

    @property
    def fps(self) -> float:
        return self.frames / self.seconds


def push(runner: pyneat.ModelRunner, inputs: list[pyneat.Tensor], name: str) -> None:
    if not runner.push(inputs):
        raise RuntimeError(f"the {name} rejected a frame")


def drain(runner: pyneat.ModelRunner, name: str, pushed: dict[str, int]) -> Iterator[list[pyneat.Tensor]]:
    """Each output until the runner's end of stream. Fewer outputs than frames pushed means a stall.

    Core's pull returns no tensors both at end of stream and on a timeout, so the count tells them apart.
    """
    pulled = 0
    while True:
        sample = runner.pull(TIMEOUT_MS)
        if sample is None or not sample.tensors:
            break

        pulled += 1
        yield sample.tensors
        # Return the outputs to the runner before waiting for the next frame.
        del sample

    if pulled != pushed[name]:
        raise RuntimeError(f"the {name} stalled: {pulled} of {pushed[name]} frames came out within {TIMEOUT_MS} ms")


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


def measure_throughput(backbone: pyneat.ModelRunner, decoder: pyneat.ModelRunner, image: pyneat.Tensor) -> Throughput:
    """Frames per second and board telemetry with every stage busy, each on a different frame. The measured span
    starts after WARMUP_FRAMES outputs and lasts at least MEASURED_FRAMES frames and MIN_DURATION_S seconds."""
    monitor = pyneat.TelemetryMonitor()
    measured = threading.Event()
    throughput: Throughput | None = None
    pushed = {"backbone": 0, "decoder": 0}

    def push_inputs() -> None:
        try:
            while not measured.is_set():
                push(backbone, [image], "backbone")
                pushed["backbone"] += 1
        finally:
            # End of stream follows the last frame through the backbone, then the decoder.
            backbone.close_input()

    def forward_proposals() -> None:
        try:
            for outputs in drain(backbone, "backbone", pushed):
                push(decoder, RfDetrSegMedium.decoder_inputs(outputs), "decoder")
                pushed["decoder"] += 1
                # The decoder holds its inputs now, so the backbone gets its output buffers back.
                del outputs
        finally:
            decoder.close_input()

    def pull_outputs() -> None:
        nonlocal throughput
        outputs, started = 0, 0.0

        for tensors in drain(decoder, "decoder", pushed):
            # Return the decoder's output buffers before the next pull.
            del tensors
            outputs += 1

            if outputs == WARMUP_FRAMES:
                monitor.start()
                started = time.perf_counter()
            elif outputs > WARMUP_FRAMES and not measured.is_set():
                frames, seconds = outputs - WARMUP_FRAMES, time.perf_counter() - started
                if frames >= MEASURED_FRAMES and seconds >= MIN_DURATION_S:
                    throughput = Throughput(frames, seconds, monitor.stop())
                    measured.set()

        if throughput is None:
            raise RuntimeError("the pipeline stopped before the measured span ended")

    try:
        run_together(push_inputs, forward_proposals, pull_outputs, runners=(backbone, decoder))
    finally:
        # A failure inside the measured span leaves the monitor running.
        if monitor.running():
            monitor.stop()

    return throughput


def save_report(
    output: Path,
    image: str,
    image_size: tuple[int, int],
    latencies: list[float],
    throughput: Throughput,
    models: dict[str, pyneat.Model],
    components: dict[str, model_report.Report],
) -> None:
    width, height = image_size
    benchmark_report = pyneat.BenchmarkReport()
    benchmark_report.latency_ms = float(np.mean(latencies) * 1000)
    benchmark_report.latency_p50_ms = percentile_ms(latencies, 50)
    benchmark_report.latency_p95_ms = percentile_ms(latencies, 95)
    benchmark_report.latency_p99_ms = percentile_ms(latencies, 99)

    benchmark_report.fps = throughput.fps
    benchmark_report.throughput_duration_ms = throughput.seconds * 1000
    benchmark_report.throughput_samples = throughput.frames

    report = model_report.from_performance(
        benchmark_report,
        models,
        workload=(
            f"{image}, {width}x{height} RGB prepared on the CPU as float32 {IMAGE_SIZE}x{IMAGE_SIZE}x3: "
            f"antialiased bilinear resize to {IMAGE_SIZE}x{IMAGE_SIZE} and ImageNet normalization; "
            f"input quantization, backbone, top {QUERY_COUNT} proposals on the CPU, and decoder up to its mask logits, "
            f"pipelined {QUEUE_DEPTH} frames deep. "
            "Not timed: image decoding, the CPU resize and normalization, final CPU box decoding and bilinear mask "
            "resizing."
        ),
        telemetry=throughput.telemetry,
        components=components,
    )
    report.save(output)

    print(
        f"{benchmark_report.fps:.1f} FPS over {throughput.frames} frames in {throughput.seconds:.1f} s; "
        f"latency {benchmark_report.latency_ms:.2f} ms over {len(latencies)} frames"
    )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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


def load_inputs(dataset_dir: Path) -> tuple[Path, np.ndarray]:
    """One val2017 image, chosen with a fixed seed so every run measures the same input, as HWC uint8 RGB."""
    images = sorted((dataset_dir / IMAGES).glob("*.jpg"))
    if not images:
        raise SystemExit(f"{dataset_dir} has no images under {IMAGES}/")

    path = random.Random(0).choice(images)

    return path, read_rgb(path)


def benchmark(models: dict[str, pyneat.Model], image: pyneat.Tensor) -> tuple[list[float], Throughput]:
    """The whole model's latency and throughput on the prepared tensor, on runners closed before this returns."""
    with ExitStack() as runners:
        backbone, decoder = build_runners(models, image, runners)
        latencies = measure_latency(backbone, decoder, image)
        throughput = measure_throughput(backbone, decoder, image)

    return latencies, throughput


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    mpks = parse_mpks(args.mpk)
    image_path, image = load_inputs(args.dataset_dir)

    # The package stays in place until every measurement that may read its MPKs has finished.
    with model_package("rf_detr_seg_medium", mpks) as model_package_dir:
        with RfDetrSegMedium(model_package_dir) as segmenter:
            # The class's output checks stop the stage before timing if the runner fails.
            segmenter.infer(image)

        # Reuse the same models and prepared tensor once the prediction has closed its runners.
        prepared = RfDetrSegMedium.frame_tensor(image)
        models = {"backbone": segmenter.backbone, "decoder": segmenter.decoder}
        latencies, throughput = benchmark(models, prepared)

        # Each component alone, once the whole model's runners have closed, so nothing else runs on the MLA.
        components = {
            name: measure_component(name, model, [prepared] if name == "backbone" else None)
            for name, model in models.items()
        }

        height, width = image.shape[:2]
        save_report(
            args.output,
            f"{args.dataset_id} {image_path.name}",
            (width, height),
            latencies,
            throughput,
            models,
            components,
        )

    print(f"CPU transform: {transform_ms(image):.2f} ms per image, mean of {TRANSFORM_RUNS} runs", flush=True)


if __name__ == "__main__":
    main()
