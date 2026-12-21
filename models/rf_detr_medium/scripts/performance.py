r"""Benchmark RF-DETR Medium with Neat Core and save its report.

The script times one COCO image in a 720p frame, from RGB pixels to final boxes: Neat's preprocessing and the backbone,
the top 300 proposals on the CPU, the decoder with Neat's DetrFocal box decoder, and CPU box scaling and category
filtering. Latency times infer() on one frame at a time. Throughput runs the stages on different frames at the same
time. The script then measures each component alone on real inputs from the same frame.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/rf_detr_medium.

    ~/pyneat/bin/python models/rf_detr_medium/scripts/performance.py \
        --mpk backbone=build/rf_detr_medium/w8a16_w16a16/backbone/rf_detr_medium_w8a16_w16a16_backbone_mpk.tar.gz \
        --mpk decoder=build/rf_detr_medium/w8a16_w16a16/decoder/rf_detr_medium_w8a16_w16a16_decoder_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json for the whole model and
backbone-benchmark-report.json and decoder-benchmark-report.json beside it. For another build profile, replace
w8a16_w16a16 in the paths.
"""

# Copied from models/rf_detr_nano/scripts/performance.py

from __future__ import annotations

import threading
import time
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import RfDetrMedium
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import (
    Throughput,
    component_inputs,
    core_report,
    drain,
    load_inputs,
    parse_args,
    parse_mpks,
    push,
    queued_runners,
    run_together,
)

IMAGE_SIZE = 576
QUERY_COUNT = RfDetrMedium.QUERY_COUNT
# Frames each runner keeps in flight in the throughput pass.
QUEUE_DEPTH = 4
WARMUP_FRAMES = 100
MEASURED_FRAMES = 1_000
# Core's runs of each component alone, after the whole model, measure as many samples as a single-component benchmark.
COMPONENT_SAMPLES = 1_000
MIN_DURATION_S = 60
TIMEOUT_MS = 10_000
IMAGES = "val2017"


def benchmark(detector: RfDetrMedium, frame: np.ndarray) -> tuple[list[float], Throughput]:
    """The whole model's latency and throughput on the frame, on runners closed before this returns."""
    with detector:
        latencies = measure_latency(detector, frame)

    with queued_runners(detector, frame, queue_depth=QUEUE_DEPTH, timeout_ms=TIMEOUT_MS) as (backbone, decoder):
        throughput = measure_throughput(detector, frame, backbone, decoder)

    return latencies, throughput


def measure_latency(detector: RfDetrMedium, frame: np.ndarray) -> list[float]:
    """Seconds from the RGB frame to its final boxes with nothing else in flight, after the warm-up."""
    for _ in range(WARMUP_FRAMES):
        detector.infer(frame, timeout_ms=TIMEOUT_MS)

    seconds: list[float] = []
    ends = time.perf_counter() + MIN_DURATION_S
    while len(seconds) < MEASURED_FRAMES or time.perf_counter() < ends:
        started = time.perf_counter()
        detector.infer(frame, timeout_ms=TIMEOUT_MS)
        seconds.append(time.perf_counter() - started)

    return seconds


def measure_throughput(
    detector: RfDetrMedium, frame: np.ndarray, backbone: pyneat.ModelRunner, decoder: pyneat.ModelRunner
) -> Throughput:
    """Frames per second and board telemetry with every stage busy, each on a different frame. The measured span
    starts after WARMUP_FRAMES decoded frames and lasts at least MEASURED_FRAMES frames and MIN_DURATION_S seconds."""
    monitor = pyneat.TelemetryMonitor()
    measured = threading.Event()
    throughput: Throughput | None = None
    pushed = {"backbone": 0, "decoder": 0}
    height, width = frame.shape[:2]

    def push_inputs() -> None:
        try:
            while not measured.is_set():
                push(backbone, [detector.frame_tensor(frame)], "backbone")
                pushed["backbone"] += 1
        finally:
            # End of stream follows the last frame through the backbone, then the decoder.
            backbone.close_input()

    def forward_proposals() -> None:
        try:
            for outputs in drain(backbone, "backbone", pushed, TIMEOUT_MS):
                push(decoder, detector.decoder_inputs(outputs), "decoder")
                pushed["decoder"] += 1
                # The decoder holds its inputs now, so the backbone gets its output buffers back.
                del outputs
        finally:
            decoder.close_input()

    def decode_outputs() -> None:
        nonlocal throughput
        decoded, started = 0, 0.0

        for outputs in drain(decoder, "decoder", pushed, TIMEOUT_MS):
            detector.detections(outputs, width, height)
            decoded += 1
            # Return the decoder's output buffers before the next pull.
            del outputs

            if decoded == WARMUP_FRAMES:
                monitor.start()
                started = time.perf_counter()
            elif decoded > WARMUP_FRAMES and not measured.is_set():
                frames, seconds = decoded - WARMUP_FRAMES, time.perf_counter() - started
                if frames >= MEASURED_FRAMES and seconds >= MIN_DURATION_S:
                    throughput = Throughput(frames, seconds, monitor.stop())
                    measured.set()

        if throughput is None:
            raise RuntimeError("the pipeline stopped before the measured span ended")

    try:
        run_together(push_inputs, forward_proposals, decode_outputs, runners=(backbone, decoder))
    finally:
        # A failure inside the measured span leaves the monitor running.
        if monitor.running():
            monitor.stop()

    return throughput


def measure_component(name: str, model: pyneat.Model, inputs: list[pyneat.Tensor] | None = None) -> model_report.Report:
    """One component on its own, after the whole model: Core's benchmark of the Model the whole model ran, with its
    options, on real inputs when given or Core's synthetic inputs otherwise, giving its latency, throughput, power and
    MLA stats. These never enter the whole model's numbers."""
    options = pyneat.BenchmarkOptions()
    source = "Core's synthetic inputs"
    if inputs is not None:
        options.inputs = inputs
        source = f"real inputs from the {FRAME_WIDTH}x{FRAME_HEIGHT} frame"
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


def save_report(
    output: Path,
    image: str,
    latencies: list[float],
    throughput: Throughput,
    models: dict[str, pyneat.Model],
    components: dict[str, model_report.Report],
) -> None:
    benchmark_report = core_report(latencies, throughput)
    report = model_report.from_performance(
        benchmark_report,
        models,
        workload=(
            f"{image} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing stretched to "
            f"{IMAGE_SIZE}x{IMAGE_SIZE}, backbone, top {QUERY_COUNT} proposals on the CPU, decoder with Neat "
            f"DetrFocal box decode, and CPU box scaling and category filtering. Throughput overlaps these stages "
            f"on different frames, {QUEUE_DEPTH} queued per component. "
            "Not timed: CPU image decoding and 720p letterboxing."
        ),
        telemetry=throughput.telemetry,
        components=components,
    )
    report.save(output)

    print(
        f"{benchmark_report.fps:.1f} FPS over {throughput.frames} frames in {throughput.seconds:.1f} s; "
        f"latency {benchmark_report.latency_ms:.2f} ms over {len(latencies)} frames"
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv, __doc__)
    mpks = parse_mpks(args.mpk)
    image, frame = load_inputs(args.dataset_dir, IMAGES)

    # The package stays in place until every measurement that may read its MPKs has finished.
    with model_package("rf_detr_medium", mpks) as model_package_dir:
        with RfDetrMedium(model_package_dir) as detector:
            detector.infer(frame)

        latencies, throughput = benchmark(detector, frame)

        # Each component alone, once the whole model's runners have closed, so nothing else runs on the MLA.
        inputs = component_inputs(detector, frame, timeout_ms=TIMEOUT_MS)
        models = {"backbone": detector.backbone, "decoder": detector.decoder}
        components = {name: measure_component(name, model, inputs[name]) for name, model in models.items()}

        save_report(args.output, f"{args.dataset_id} {image.name}", latencies, throughput, models, components)


if __name__ == "__main__":
    main()
