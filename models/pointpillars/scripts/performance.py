"""Benchmark PointPillars with Neat Core and save its report.

PointPillars has no benchmark dataset: the Dataset Registry holds no LiDAR point clouds. The script builds one fixed
input instead, 8,000 decorated pillars of seeded points, about as many pillars as a KITTI scan cropped to the front
camera fills. Given --mpk pfn=<path> --mpk backbone=<path>, it measures the whole model on that input: the pillar
feature network, the scatter of its features onto the bird's-eye-view grid on the CPU, and the backbone, each stage
working on a different frame at the same time. Then it measures each component alone with Core's benchmark on the same
input, for its own latency, throughput, power and MLA stats beside the whole model's, and records each MPK's
execution plan.
"""

from __future__ import annotations

import argparse
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import model_report
import numpy as np
import pyneat

COMPONENT_IDS = ("pfn", "backbone")
# Same as surgery.py: OpenPCDet's pointpillar.yaml grid, and the pillar feature network's input and output.
POINT_CLOUD_RANGE = (0.0, -39.68, -3.0, 69.12, 39.68, 1.0)
VOXEL_SIZE = (0.16, 0.16, 4.0)
GRID_ROWS, GRID_COLS = 496, 432
MAX_PILLARS, POINTS_PER_PILLAR, POINT_FEATURES = 12000, 32, 10
PILLAR_FEATURES = 64
# KITTI scans cropped to the front camera's view fill 3,000 to 9,000 pillars.
BENCHMARK_PILLARS = 8000
BENCHMARK_SEED = 485
WARMUP_FRAMES = 100
MEASURED_FRAMES = 1000
# Core's runs of each component alone, after the whole model, measure as many samples as a single-component benchmark.
COMPONENT_SAMPLES = 1000
MIN_DURATION_S = 60
TIMEOUT_MS = 10000
# Frames each runner may queue; deeper queues add latency without adding throughput.
QUEUE_DEPTH = 4
NOT_TIMED = "Not timed: voxelization and point decoration, anchor decode and rotated NMS"


def tensor_options() -> pyneat.ModelOptions:
    """Each component's input is a tensor the application builds, with no image preprocessing."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Tensor
    options.preprocess.resize.enable = pyneat.AutoFlag.Off
    options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
    options.preprocess.normalize.enable = pyneat.AutoFlag.Off
    return options


def benchmark_pillars() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The fixed input: decorated pillars as the README's preprocessing writes them, [12000, 32, 10] with the pillars
    after BENCHMARK_PILLARS zero, and each pillar's grid row and column.

    Same as surgery.synthetic_voxels and surgery.decorate: each pillar sits in its own random cell and holds 1 to 32
    points, mostly few, as KITTI pillars do.
    """
    rng = np.random.default_rng(BENCHMARK_SEED)
    cells = rng.choice(GRID_ROWS * GRID_COLS, size=BENCHMARK_PILLARS, replace=False)
    rows, cols = np.divmod(cells, GRID_COLS)
    counts = np.minimum(rng.geometric(0.4, BENCHMARK_PILLARS), POINTS_PER_PILLAR)
    x_min, y_min, z_min, _, _, z_max = POINT_CLOUD_RANGE
    corner = np.stack([x_min + cols * VOXEL_SIZE[0], y_min + rows * VOXEL_SIZE[1]], axis=-1)
    xy = corner[:, None, :] + rng.random((BENCHMARK_PILLARS, POINTS_PER_PILLAR, 2)) * VOXEL_SIZE[:2]
    z = np.clip(rng.normal(-1.2, 0.7, (BENCHMARK_PILLARS, POINTS_PER_PILLAR, 1)), z_min, z_max - 0.01)
    intensity = rng.random((BENCHMARK_PILLARS, POINTS_PER_PILLAR, 1))
    used = (np.arange(POINTS_PER_PILLAR)[None, :] < counts[:, None])[..., None]
    points = (np.concatenate([xy, z, intensity], axis=-1) * used).astype(np.float32)
    xyz = points[..., :3].astype(np.float64)
    mean = (xyz * used).sum(axis=1, keepdims=True) / counts[:, None, None]
    centre = np.stack([corner[:, 0] + VOXEL_SIZE[0] / 2, corner[:, 1] + VOXEL_SIZE[1] / 2,
                       np.full(BENCHMARK_PILLARS, z_min + VOXEL_SIZE[2] / 2)], axis=-1)[:, None, :]
    pillars = np.zeros((MAX_PILLARS, POINTS_PER_PILLAR, POINT_FEATURES), dtype=np.float32)
    pillars[:BENCHMARK_PILLARS] = np.concatenate([points, xyz - mean, xyz - centre], axis=-1) * used
    return pillars, rows, cols


class Scatter:
    """The application's step between the components: each used pillar's features to its grid cell.

    Every frame fills the same cells, so the cells the input leaves empty stay zero from the first frame.
    """

    def __init__(self, rows: np.ndarray, cols: np.ndarray):
        self.rows, self.cols = rows, cols
        self.grid = np.zeros((GRID_ROWS, GRID_COLS, PILLAR_FEATURES), dtype=np.float32)

    def __call__(self, pillar_features: pyneat.Tensor) -> pyneat.Tensor:
        features = pillar_features.to_numpy(copy=False).reshape(MAX_PILLARS, PILLAR_FEATURES)
        self.grid[self.rows, self.cols] = features[: len(self.rows)]
        # The backbone may read the grid after the next frame's scatter starts, so each frame gets its own copy.
        return pyneat.Tensor.from_numpy(
            self.grid, copy=True, layout=pyneat.TensorLayout.HWC, memory=pyneat.TensorMemory.EV74
        )


def percentile_ms(seconds: list[float], percentile: float) -> float:
    return float(np.percentile(seconds, percentile) * 1000)


def measure_component(name: str, model: pyneat.Model, inputs: list[pyneat.Tensor]) -> model_report.Report:
    """One component on its own, after the whole model: Core's benchmark on the input the whole model gave it. These
    numbers never enter the whole model's."""
    options = pyneat.BenchmarkOptions()
    options.num_samples = COMPONENT_SAMPLES
    options.min_duration_ms = MIN_DURATION_S * 1000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = inputs
    model_report.log(f"measuring {name} alone")
    benchmark = model.benchmark(options)
    model_report.log(f"{name} alone: {benchmark.fps:.1f} inferences/s, mean latency {benchmark.latency_ms:.2f} ms")
    workloads = {
        "pfn": f"pfn alone: {BENCHMARK_PILLARS} seeded decorated pillars in its [12000, 32, 10] float32 input",
        "backbone": f"backbone alone: the grid that pfn and the scatter made from {BENCHMARK_PILLARS} seeded pillars",
    }
    return model_report.from_performance(benchmark, {name: model}, workload=workloads[name])


def build_runners(
    models: dict[str, pyneat.Model], pillars: pyneat.Tensor, scatter: Scatter
) -> tuple[pyneat.ModelRunner, pyneat.ModelRunner, pyneat.Tensor]:
    """A runner for each model, and the grid of one real pfn output, which builds the backbone's runner."""
    run_options = pyneat.RunOptions()
    run_options.queue_depth = QUEUE_DEPTH
    run_options.overflow_policy = pyneat.OverflowPolicy.Block
    pfn = models["pfn"].build([pillars], run_options=run_options)
    (features,) = pfn.run([pillars], timeout_ms=TIMEOUT_MS)
    grid = scatter(features)
    backbone = models["backbone"].build([grid], run_options=run_options)
    return pfn, backbone, grid


def infer_one(pfn: pyneat.ModelRunner, backbone: pyneat.ModelRunner, pillars: pyneat.Tensor, scatter: Scatter) -> None:
    (features,) = pfn.run([pillars], timeout_ms=TIMEOUT_MS)
    heads = backbone.run([scatter(features)], timeout_ms=TIMEOUT_MS)
    if len(heads) != 3:
        raise RuntimeError(f"Expected the backbone's cls, box and dir, got {len(heads)} tensors")


def measure_latency(
    pfn: pyneat.ModelRunner, backbone: pyneat.ModelRunner, pillars: pyneat.Tensor, scatter: Scatter
) -> list[float]:
    """Seconds per frame through all three stages with nothing else in flight, after the warm-up."""
    for _ in range(WARMUP_FRAMES):
        infer_one(pfn, backbone, pillars, scatter)
    seconds: list[float] = []
    ends = time.perf_counter() + MIN_DURATION_S
    while len(seconds) < MEASURED_FRAMES or time.perf_counter() < ends:
        started = time.perf_counter()
        infer_one(pfn, backbone, pillars, scatter)
        seconds.append(time.perf_counter() - started)
    return seconds


@dataclass(frozen=True)
class Throughput:
    """The measured span of the throughput pass: the frames the backbone output, how long they took, and the board
    telemetry sampled over the same span."""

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
    while tensors := runner.pull(TIMEOUT_MS).tensors:
        pulled += 1
        yield tensors
        # Return the outputs to the runner before waiting for the next frame.
        del tensors
    if pulled != pushed[name]:
        raise RuntimeError(f"the {name} stalled: {pulled} of {pushed[name]} frames came out within {TIMEOUT_MS} ms")


def run_together(*stages: Callable[[], None], runners: tuple[pyneat.ModelRunner, ...]) -> None:
    """Run each stage on its own thread. The first failure ends every runner's input, which unblocks a stage
    waiting to push, and is raised once all stages stop."""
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


def measure_throughput(
    pfn: pyneat.ModelRunner, backbone: pyneat.ModelRunner, pillars: pyneat.Tensor, scatter: Scatter
) -> Throughput:
    """Frames per second and board telemetry with every stage busy, each on a different frame. The measured span
    starts after WARMUP_FRAMES outputs and lasts at least MEASURED_FRAMES frames and MIN_DURATION_S seconds."""
    monitor = pyneat.TelemetryMonitor()
    measured = threading.Event()
    throughput: Throughput | None = None
    pushed = {"pfn": 0, "backbone": 0}

    def push_pillars() -> None:
        try:
            while not measured.is_set():
                push(pfn, [pillars], "pfn")
                pushed["pfn"] += 1
        finally:
            # End of stream follows the last frame through pfn, then the backbone.
            pfn.close_input()

    def scatter_features() -> None:
        try:
            for (features,) in drain(pfn, "pfn", pushed):
                push(backbone, [scatter(features)], "backbone")
                pushed["backbone"] += 1
                del features
        finally:
            backbone.close_input()

    def pull_heads() -> None:
        nonlocal throughput
        outputs, started = 0, 0.0
        for heads in drain(backbone, "backbone", pushed):
            del heads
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
        run_together(push_pillars, scatter_features, pull_heads, runners=(pfn, backbone))
    finally:
        # A failure inside the measured span leaves the monitor running.
        if monitor.running():
            monitor.stop()
        pfn.close()
        backbone.close()
    return throughput


def write_report(
    output: Path,
    latencies: list[float],
    throughput: Throughput,
    models: dict[str, pyneat.Model],
    components: dict[str, model_report.Report],
) -> None:
    benchmark = pyneat.BenchmarkReport()
    benchmark.latency_ms = float(np.mean(latencies) * 1000)
    benchmark.latency_p50_ms = percentile_ms(latencies, 50)
    benchmark.latency_p95_ms = percentile_ms(latencies, 95)
    benchmark.latency_p99_ms = percentile_ms(latencies, 99)
    benchmark.fps = throughput.fps
    benchmark.throughput_duration_ms = throughput.seconds * 1000
    benchmark.throughput_samples = throughput.frames
    report = model_report.from_performance(
        benchmark,
        models,
        workload=(
            f"{BENCHMARK_PILLARS} seeded decorated pillars, pfn, the scatter onto the {GRID_ROWS}x{GRID_COLS} grid "
            f"on the CPU, and backbone, pipelined {QUEUE_DEPTH} frames deep; {NOT_TIMED}"
        ),
        telemetry=throughput.telemetry,
        components=components,
    )
    report.save(output)
    print(
        f"{benchmark.fps:.1f} FPS over {throughput.frames} frames in {throughput.seconds:.1f} s; "
        f"latency {benchmark.latency_ms:.2f} ms over {len(latencies)} frames"
    )


def benchmark_pipeline(mpks: dict[str, Path], output: Path) -> None:
    models = {component_id: pyneat.Model(str(mpks[component_id]), tensor_options()) for component_id in COMPONENT_IDS}
    values, rows, cols = benchmark_pillars()
    pillars = pyneat.Tensor.from_numpy(
        values, copy=True, layout=pyneat.TensorLayout.HWC, memory=pyneat.TensorMemory.EV74
    )
    scatter = Scatter(rows, cols)
    pfn, backbone, grid = build_runners(models, pillars, scatter)
    latencies = measure_latency(pfn, backbone, pillars, scatter)
    throughput = measure_throughput(pfn, backbone, pillars, scatter)
    # Each component alone, once the whole model's runners have closed, so nothing else runs on the MLA.
    inputs = {"pfn": [pillars], "backbone": [grid]}
    components = {name: measure_component(name, model, inputs[name]) for name, model in models.items()}
    write_report(output, latencies, throughput, models, components)


def parse_mpks(values: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(mpks) != len(values) or set(mpks) != set(COMPONENT_IDS):
        raise SystemExit("--mpk must name exactly pfn=<path> and backbone=<path>")
    return {component_id: Path(mpks[component_id]) for component_id in COMPONENT_IDS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", action="append", required=True, help="component=path, for each component")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args()
    benchmark_pipeline(parse_mpks(args.mpk), args.output)


if __name__ == "__main__":
    main()
