"""Benchmark Faster R-CNN end-to-end and per component with Neat Core on a COCO image.

See docs/getting-started.md for DevKit setup and benchmark commands.
"""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import FasterRcnnResnet50FpnV2
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, load_frame
from model_inputs.package import model_package
from model_report.performance import parse_mpks, parse_multi_performance_args
from utils.performance_helpers import Throughput, core_report, drain, push, queued_runners, run_together

COMPONENTS = ("backbone", "box_head")
WARMUP_FRAMES = 100
MEASURED_FRAMES = 1_000
# Core's runs of each component alone, after the whole model, measure as many samples as a single-component benchmark.
COMPONENT_SAMPLES = 1_000
MIN_DURATION_S = 60
TIMEOUT_MS = 10_000
# Frames each runner may queue. Deeper queues add latency without adding throughput.
QUEUE_DEPTH = 4
IMAGES = "val2017"


def benchmark(detector: FasterRcnnResnet50FpnV2, frame: np.ndarray) -> tuple[list[float], Throughput]:
    with detector:
        latencies = measure_latency(detector, frame)

    with queued_runners(detector, frame, queue_depth=QUEUE_DEPTH, timeout_ms=TIMEOUT_MS) as (backbone, box_head):
        throughput = measure_throughput(detector, frame, backbone, box_head)

    return latencies, throughput


def measure_latency(detector: FasterRcnnResnet50FpnV2, frame: np.ndarray) -> list[float]:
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
    detector: FasterRcnnResnet50FpnV2, frame: np.ndarray, backbone: pyneat.ModelRunner, box_head: pyneat.Run
) -> Throughput:
    """Overlap frames across the three stages. Count a frame only after decoding its boxes."""
    monitor = pyneat.TelemetryMonitor()
    measured = threading.Event()
    throughput: Throughput | None = None
    pushed = {"backbone": 0, "box head": 0}
    # The proposals of the frames in the box head, which returns frames in order.
    in_flight: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()
    height, width = frame.shape[:2]

    def push_frames() -> None:
        try:
            while not measured.is_set():
                push(backbone, [detector.frame_tensor(frame)], "backbone")
                pushed["backbone"] += 1
        finally:
            # End of stream follows the last frame through the backbone, then the box head.
            backbone.close_input()

    def forward_regions() -> None:
        try:
            for outputs in drain(backbone, "backbone", pushed, TIMEOUT_MS):
                inputs, proposals = detector.box_head_inputs(outputs, width, height)
                # The regions are pooled, so the backbone gets its output buffer back.
                del outputs
                in_flight.put(proposals)
                push(box_head, inputs, "box head")
                pushed["box head"] += 1
        finally:
            box_head.close_input()

    def decode_boxes() -> None:
        nonlocal throughput
        decoded, started = 0, 0.0

        for outputs in drain(box_head, "box head", pushed, TIMEOUT_MS):
            detector.detections(outputs, in_flight.get_nowait(), width, height)
            decoded += 1
            # Return the box head's output buffers before the next pull.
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
        run_together(push_frames, forward_regions, decode_boxes, runners=(backbone, box_head))
    finally:
        # A failure inside the measured span leaves the monitor running.
        if monitor.running():
            monitor.stop()
    return throughput


def measure_component(name: str, model: pyneat.Model, inputs: list[pyneat.Tensor] | None = None) -> model_report.Report:
    """Measure one component alone on real inputs when given, or Core's synthetic inputs otherwise."""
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
            f"{image} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing letterboxed to "
            f"{FasterRcnnResnet50FpnV2.INPUT_WIDTH}x{FasterRcnnResnet50FpnV2.INPUT_HEIGHT}, backbone, "
            f"{FasterRcnnResnet50FpnV2.REGIONS} proposals and RoIAlign on the CPU, box head, and box decoding and NMS "
            f"on the CPU. Throughput overlaps these stages on different frames, {QUEUE_DEPTH} queued per component. "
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
    args = parse_multi_performance_args(__doc__, argv)
    args.output.mkdir(parents=True, exist_ok=True)
    mpks = parse_mpks(args.mpk, COMPONENTS)
    image, frame = load_frame(args.dataset_dir, IMAGES)

    with model_package("faster_rcnn_resnet50_fpn_v2", mpks) as model_package_dir:
        # Check a prediction, then start the benchmark with fresh runners.
        with FasterRcnnResnet50FpnV2(model_package_dir) as detector:
            detector.infer(frame)

        latencies, throughput = benchmark(detector, frame)
        # Model.benchmark quantizes its input itself, so the box head gets the frame's regions as float32 values.
        regions = pyneat.Tensor.from_numpy(detector.region_values(), copy=True, layout=pyneat.TensorLayout.HWC)
        inputs = {"backbone": [detector.frame_tensor(frame)], "box_head": [regions]}
        models = {"backbone": detector.backbone, "box_head": detector.box_head}
        components = {name: measure_component(name, model, inputs[name]) for name, model in models.items()}

        save_report(args.output, f"{args.dataset_id} {image.name}", latencies, throughput, models, components)


if __name__ == "__main__":
    main()
