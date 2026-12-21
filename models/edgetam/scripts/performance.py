r"""Benchmark EdgeTAM with Neat Core as it tracks one object through a video, and save its report.

The timed unit is one tracked frame: Neat's preprocessing and the image encoder, the memory attention over the memory
bank, the mask decoder, the mask choice and upsampling on the CPU, the memory encoder, and resizing the mask to the
frame on the CPU. The input is the first frame of one seeded DAVIS 2017 val sequence, letterboxed into a 720p frame.
Edgetam clicks an annotated object and tracks one frame, then the timed passes track repeats of that frame.

Latency runs one frame at a time and prints the image encoder's and the tracking's shares. In the throughput pass the
image encoder works ahead on the next frames, while the other three components run in order, because each frame's
memory attention needs the previous frame's memory. Each component is then measured alone with Core's benchmark, the
image encoder on the same 720p frame and the others on Core's synthetic inputs.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/edgetam.

    build=build/edgetam/w16a16_w8a16_w16a16_w8a8
    ~/pyneat/bin/python models/edgetam/scripts/performance.py \
        --mpk image_encoder=$build/image_encoder/edgetam_w16a16_w8a16_w16a16_w8a8_image_encoder_mpk.tar.gz \
        --mpk memory_attention=$build/memory_attention/edgetam_w16a16_w8a16_w16a16_w8a8_memory_attention_mpk.tar.gz \
        --mpk mask_decoder=$build/mask_decoder/edgetam_w16a16_w8a16_w16a16_w8a8_mask_decoder_mpk.tar.gz \
        --mpk memory_encoder=$build/memory_encoder/edgetam_w16a16_w8a16_w16a16_w8a8_memory_encoder_mpk.tar.gz \
        --dataset davis-2017-val=/media/nvme/datasets/davis-2017-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json for the whole model and one
<component>-benchmark-report.json per component beside it.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import Edgetam, TrackingState
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package
from utils.performance_helpers import (
    Throughput,
    object_click,
    parse_args,
    parse_mpks,
    run_together,
    sample_image,
    save_report,
)

COMPONENTS = list(Edgetam.COMPONENTS)
IMAGE_SIZE = Edgetam.IMAGE_SIZE
MEMORY_SLOTS, OBJECT_POINTERS = Edgetam.MEMORY_SLOTS, Edgetam.OBJECT_POINTERS
# A 16-pointer bank is full after this many frames, so the measured frames all attend to a full bank.
WARMUP_FRAMES = 20
MEASURED_FRAMES = 1000
# Core's runs of each component alone, after the whole model, measure as many samples as a single-component benchmark.
COMPONENT_SAMPLES = 1000
MIN_DURATION_S = 60
TIMEOUT_MS = 10000
# Frames the image encoder may work ahead of the tracker. More adds latency without adding throughput.
QUEUE_DEPTH = 2
SPLIT = "val"


def load_inputs(dataset: Path) -> tuple[Path, np.ndarray]:
    """The seeded first frame, letterboxed into the 720p benchmark frame."""
    image = sample_image(dataset, SPLIT)
    return image, letterbox_to_720p(read_rgb(image))


def benchmark(
    model: Edgetam, state: TrackingState, frame: pyneat.Tensor
) -> tuple[list[float], dict[str, float], Throughput]:
    """The whole model's latency and throughput on the frame, continuing the prompted state.

    The image encoder gets its own queued runner, so it can work ahead of the tracking. Edgetam builds the other
    three components' runners on the first tracked frame, inside the warm-up, and closes them before this returns.
    """
    queued = pyneat.RunOptions()
    queued.queue_depth = QUEUE_DEPTH
    with model:
        encoder = model.image_encoder.build([frame], run_options=queued)
        try:
            latencies, steps_ms = measure_latency(model, state, encoder, frame)
            throughput = measure_throughput(model, state, encoder, frame)
        finally:
            encoder.close()
    return latencies, steps_ms, throughput


def measure_latency(
    model: Edgetam, state: TrackingState, encoder: pyneat.ModelRunner, frame: pyneat.Tensor
) -> tuple[list[float], dict[str, float]]:
    """Seconds per tracked frame with nothing else in flight, after the warm-up, and the mean milliseconds of the
    image encoder and of the tracking that follows it."""
    for _ in range(WARMUP_FRAMES):
        track_encoded(model, encoder.run([frame], timeout_ms=TIMEOUT_MS), state)
    seconds: list[float] = []
    encoding: list[float] = []
    ends = time.perf_counter() + MIN_DURATION_S
    while len(seconds) < MEASURED_FRAMES or time.perf_counter() < ends:
        started = time.perf_counter()
        encoded = encoder.run([frame], timeout_ms=TIMEOUT_MS)
        encoded_at = time.perf_counter()
        track_encoded(model, encoded, state)
        # Return the image encoder's output buffers before the next frame.
        del encoded
        seconds.append(time.perf_counter() - started)
        encoding.append(encoded_at - started)
    steps_ms = {"image_encoder": float(np.mean(encoding) * 1000)}
    steps_ms["tracking"] = float(np.mean(seconds) * 1000) - steps_ms["image_encoder"]
    return seconds, steps_ms


def measure_throughput(
    model: Edgetam, state: TrackingState, encoder: pyneat.ModelRunner, frame: pyneat.Tensor
) -> Throughput:
    """Tracked frames per second and board telemetry with the image encoder working ahead of the tracker. The
    measured span starts after WARMUP_FRAMES frames and lasts at least MEASURED_FRAMES frames and MIN_DURATION_S
    seconds."""
    monitor = pyneat.TelemetryMonitor()
    measured = threading.Event()
    throughput: Throughput | None = None
    pushed = 0

    def push_frames() -> None:
        nonlocal pushed
        try:
            while not measured.is_set():
                if not encoder.push([frame]):
                    raise RuntimeError("the image encoder rejected a frame")
                pushed += 1
        finally:
            # End of stream follows the last frame through the image encoder.
            encoder.close_input()

    def track_frames() -> None:
        nonlocal throughput
        tracked, started = 0, 0.0
        # Core's pull returns no tensors both at end of stream and on a timeout. The count below tells them apart.
        while encoded := encoder.pull(TIMEOUT_MS).tensors:
            track_encoded(model, encoded, state)
            # Return the image encoder's output buffers before the next pull.
            del encoded
            tracked += 1
            if tracked == WARMUP_FRAMES:
                monitor.start()
                started = time.perf_counter()
            elif tracked > WARMUP_FRAMES and not measured.is_set():
                frames, seconds = tracked - WARMUP_FRAMES, time.perf_counter() - started
                if frames >= MEASURED_FRAMES and seconds >= MIN_DURATION_S:
                    throughput = Throughput(frames, seconds, monitor.stop())
                    measured.set()
        if tracked != pushed:
            raise RuntimeError(f"the image encoder stalled: {tracked} of {pushed} frames came out")

    try:
        run_together(push_frames, track_frames, runner=encoder)
    finally:
        # A failure inside the measured span leaves the monitor running.
        if monitor.running():
            monitor.stop()
    return throughput


def track_encoded(model: Edgetam, encoded: list[pyneat.Tensor], state: TrackingState) -> np.ndarray:
    """Finish one tracked frame as infer() does after the image encoder: its mask logits at the frame's size."""
    return model.restore_masks(model.segment(encoded, state), FRAME_WIDTH, FRAME_HEIGHT)


def measure_component(name: str, model: pyneat.Model, frame: pyneat.Tensor | None = None) -> model_report.Report:
    """One component on its own, after the whole model: Core's benchmark of the Model the whole model ran, with its
    options, on the frame when one is given and on Core's synthetic inputs otherwise, giving its latency, throughput,
    power and MLA stats. These never enter the whole model's numbers."""
    options = pyneat.BenchmarkOptions()
    source = "Core's synthetic inputs"
    if frame is not None:
        options.inputs = [frame]
        source = f"the {FRAME_WIDTH}x{FRAME_HEIGHT} frame"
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
        workload=f"{name} alone: {source} through the options the whole model loads it with, without the CPU work "
        "between components",
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv, __doc__)
    mpks = parse_mpks(args.mpk, COMPONENTS)
    image, frame_rgb = load_inputs(args.dataset_dir)
    click = object_click(image)

    # The package stays in place until every measurement that may read its MPKs has finished.
    with model_package("edgetam", mpks) as model_package_dir:
        # The click prompts the tracked object, and one tracked frame checks every component before timing.
        with Edgetam(model_package_dir) as model:
            state = model.new_state()
            model.infer(frame_rgb, state, click=click)
            model.infer(frame_rgb, state)

        frame = Edgetam.frame_tensor(frame_rgb)
        latencies, steps_ms, throughput = benchmark(model, state, frame)

        # Each component alone, once the whole model's runners have closed, so nothing else runs on the MLA.
        # Core's synthetic image has the encoder's 1024x1024 input shape, which its frame-sized input buffers cannot
        # hold.
        components = {
            name: measure_component(name, getattr(model, name), frame if name == "image_encoder" else None)
            for name in COMPONENTS
        }
        models = {name: getattr(model, name) for name in COMPONENTS}
        frame_name = f"{args.dataset_id} {image.parent.name}/{image.name}"
        workload = (
            f"tracked frames after one click on an annotated object, on {frame_name} letterboxed to "
            f"{FRAME_WIDTH}x{FRAME_HEIGHT} RGB: Neat preprocessing stretched to {IMAGE_SIZE}x{IMAGE_SIZE}, image "
            f"encoder, memory attention over {MEMORY_SLOTS} memories and {OBJECT_POINTERS} object pointers, mask "
            f"decoder, mask choice and upsampling on the CPU, memory encoder, and resizing the mask logits to the "
            f"frame on the CPU; latency one frame at a time, throughput with the image encoder up to {QUEUE_DEPTH} "
            "frames ahead. Not timed: CPU image decoding, 720p letterboxing, copying the frame into its tensor and "
            "the first frame's click"
        )
        save_report(Path(args.output), latencies, throughput, models, components, workload=workload)

    shares = ", ".join(f"{step} {milliseconds:.2f} ms" for step, milliseconds in steps_ms.items())
    print(
        f"{throughput.fps:.2f} FPS over {throughput.frames} frames in {throughput.seconds:.1f} s; "
        f"latency {np.mean(latencies) * 1000:.2f} ms over {len(latencies)} frames: {shares}"
    )


if __name__ == "__main__":
    main()
