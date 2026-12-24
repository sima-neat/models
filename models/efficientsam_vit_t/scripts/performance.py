"""Benchmark EfficientSAM ViT-T end-to-end and per component with Neat Core on a fixed 720p scene with a box prompt.

The model declares no accuracy dataset, so the script builds a seeded scene with one object, which the prompt's box
surrounds. See docs/getting-started.md for DevKit setup and benchmark commands.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import EfficientsamVitT
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from model_report.performance import parse_mpks
from utils.performance_helpers import (
    Throughput,
    component_inputs,
    core_report,
    drain,
    object_mask,
    parse_args,
    push,
    queued_runners,
    run_together,
    scene,
)

COMPONENTS = EfficientsamVitT.COMPONENTS
IMAGE_SIZE = EfficientsamVitT.IMAGE_SIZE
# The scene's object, and the box prompt around it: (x0, y0, x1, y1) in frame pixels.
OBJECT_BOX = (430.0, 210.0, 850.0, 560.0)
POINTS, TYPES = [OBJECT_BOX[:2], OBJECT_BOX[2:]], ["box_top_left", "box_bottom_right"]
# The least intersection over union with the object that the compiled models' mask must reach. It also checks the
# encoder's MLA code, whose compile skips AFE's simulator check.
MIN_OBJECT_IOU = 0.5
# Frames each runner keeps in flight in the throughput pass.
QUEUE_DEPTH = 4
WARMUP_FRAMES = 100
MEASURED_FRAMES = 1_000
# Core's runs of each component alone, after the whole model, measure as many samples as a single-component benchmark.
COMPONENT_SAMPLES = 1_000
MIN_DURATION_S = 60
TIMEOUT_MS = 10_000


def benchmark(model: EfficientsamVitT, frame: np.ndarray) -> tuple[list[float], Throughput]:
    with model:
        latencies = measure_latency(model, frame)

    prompt = model.prompt_array(POINTS, TYPES, frame.shape[:2])
    with queued_runners(model, frame, prompt, queue_depth=QUEUE_DEPTH, timeout_ms=TIMEOUT_MS) as runners:
        throughput = measure_throughput(model, frame, *runners)

    return latencies, throughput


def measure_latency(model: EfficientsamVitT, frame: np.ndarray) -> list[float]:
    """Seconds from the RGB frame and box to the frame's mask with nothing else in flight, after the warm-up."""
    for _ in range(WARMUP_FRAMES):
        model.infer(frame, POINTS, TYPES, timeout_ms=TIMEOUT_MS)

    seconds: list[float] = []
    ends = time.perf_counter() + MIN_DURATION_S
    while len(seconds) < MEASURED_FRAMES or time.perf_counter() < ends:
        started = time.perf_counter()
        model.infer(frame, POINTS, TYPES, timeout_ms=TIMEOUT_MS)
        seconds.append(time.perf_counter() - started)

    return seconds


def measure_throughput(
    model: EfficientsamVitT,
    frame: np.ndarray,
    image_encoder: pyneat.ModelRunner,
    prompt_decoder: pyneat.ModelRunner,
) -> Throughput:
    """Frames per second and board telemetry with every stage busy, each on a different frame. The measured span
    starts after WARMUP_FRAMES masks and lasts at least MEASURED_FRAMES frames and MIN_DURATION_S seconds."""
    monitor = pyneat.TelemetryMonitor()
    measured = threading.Event()
    throughput: Throughput | None = None
    pushed = {"image encoder": 0, "prompt decoder": 0}
    height, width = frame.shape[:2]

    def push_frames() -> None:
        try:
            while not measured.is_set():
                push(image_encoder, [model.frame_tensor(frame)], "image encoder")
                pushed["image encoder"] += 1
        finally:
            # End of stream follows the last frame through the image encoder, then the prompt decoder.
            image_encoder.close_input()

    def forward_embeddings() -> None:
        try:
            for encoded in drain(image_encoder, "image encoder", pushed, TIMEOUT_MS):
                # The CPU normalizes the box prompt's points for every frame, as infer() does.
                prompt = model.prompt_array(POINTS, TYPES, (height, width))
                push(prompt_decoder, model.decoder_inputs(encoded, prompt), "prompt decoder")
                pushed["prompt decoder"] += 1
                # The decoder holds a copy, so the image encoder gets its output buffer back.
                del encoded
        finally:
            prompt_decoder.close_input()

    def build_masks() -> None:
        nonlocal throughput
        masks, started = 0, 0.0

        for decoded in drain(prompt_decoder, "prompt decoder", pushed, TIMEOUT_MS):
            model.mask(decoded, width, height)
            masks += 1
            # Return the decoder's output buffers before the next pull.
            del decoded

            if masks == WARMUP_FRAMES:
                monitor.start()
                started = time.perf_counter()
            elif masks > WARMUP_FRAMES and not measured.is_set():
                frames, seconds = masks - WARMUP_FRAMES, time.perf_counter() - started
                if frames >= MEASURED_FRAMES and seconds >= MIN_DURATION_S:
                    throughput = Throughput(frames, seconds, monitor.stop())
                    measured.set()

        if throughput is None:
            raise RuntimeError("the pipeline stopped before the measured span ended")

    try:
        run_together(push_frames, forward_embeddings, build_masks, runners=(image_encoder, prompt_decoder))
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
        source = f"real inputs from the {FRAME_WIDTH}x{FRAME_HEIGHT} scene and its box prompt"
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
            f"a fixed {FRAME_WIDTH}x{FRAME_HEIGHT} RGB scene the script builds, Neat preprocessing stretched to "
            f"{IMAGE_SIZE}x{IMAGE_SIZE}, image encoder, a fixed box prompt's points normalized on the CPU, prompt "
            "decoder, and the best mask upsampled to the frame on the CPU. Throughput overlaps these stages on "
            f"different frames, {QUEUE_DEPTH} queued per component. Not timed: building the scene."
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
    mpks = parse_mpks(args.mpk, COMPONENTS)
    frame = scene(OBJECT_BOX)

    # The package stays in place until every measurement that may read its MPKs has finished.
    with model_package("efficientsam_vit_t", mpks) as model_package_dir:
        with EfficientsamVitT(model_package_dir) as model:
            mask = model.infer(frame, POINTS, TYPES)

        # Below MIN_OBJECT_IOU the compiled models do not segment what the benchmark feeds them, so timing stops here.
        truth = object_mask(OBJECT_BOX)
        iou = float(np.sum(mask & truth) / np.sum(mask | truth))
        if iou < MIN_OBJECT_IOU:
            raise RuntimeError(
                f"the compiled models' mask covers the scene's object with IoU {iou:.3f}, below {MIN_OBJECT_IOU}"
            )
        print(f"Mask IoU with the scene's object: {iou:.3f}")

        latencies, throughput = benchmark(model, frame)

        # Each component alone, once the whole model's runners have closed, so nothing else runs on the MLA.
        prompt = model.prompt_array(POINTS, TYPES, frame.shape[:2])
        inputs = component_inputs(model, frame, prompt, timeout_ms=TIMEOUT_MS)
        models = {"image_encoder": model.image_encoder, "prompt_decoder": model.prompt_decoder}
        components = {name: measure_component(name, component, inputs[name]) for name, component in models.items()}

        save_report(args.output, latencies, throughput, models, components)


if __name__ == "__main__":
    main()
