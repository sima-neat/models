"""EdgeTAM's performance support: CLI parsing, seeded input/click selection, throughput threads and report saving."""

from __future__ import annotations

import argparse
import random
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import model_report
import numpy as np
import pyneat
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH


@dataclass(frozen=True)
class Throughput:
    """The measured span of the throughput pass: the frames tracked, how long they took, and the board telemetry
    sampled over the same span."""

    frames: int
    seconds: float
    telemetry: pyneat.Telemetry

    @property
    def fps(self) -> float:
        return self.frames / self.seconds


def sample_image(dataset: Path, split: str) -> Path:
    """The first frame of one split sequence, chosen with a fixed seed so every run measures the same input."""
    sequences = (dataset / f"{split}.txt").read_text(encoding="utf-8").split()
    frames = sorted((dataset / split / random.Random(0).choice(sequences)).glob("*.jpg"))
    if not frames:
        raise SystemExit(f"{dataset} has no frames under {split}/")
    return frames[0]


def letterbox(width: int, height: int) -> tuple[float, int, int]:
    """The scale and the left and top padding that centre a width x height image in the 1280x720 frame."""
    scale = min(FRAME_WIDTH / width, FRAME_HEIGHT / height)
    return scale, (FRAME_WIDTH - round(width * scale)) // 2, (FRAME_HEIGHT - round(height * scale)) // 2


def object_click(image: Path) -> tuple[float, float]:
    """The first frame's click, as (x, y) frame pixels: the annotated pixel farthest from the background."""
    annotation = image.parents[2] / "annotations" / image.parent.name / f"{image.stem}.png"
    objects = cv2.imread(str(annotation), cv2.IMREAD_GRAYSCALE)
    if objects is None or not objects.any():
        raise SystemExit(f"{annotation} annotates no object")
    # The mask is padded so an object touching the frame's edge still counts the edge as background.
    depth = cv2.distanceTransform(cv2.copyMakeBorder((objects > 0).astype(np.uint8), 1, 1, 1, 1, 0), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(depth[1:-1, 1:-1]), objects.shape)
    scale, left, top = letterbox(objects.shape[1], objects.shape[0])
    return left + (x + 0.5) * scale, top + (y + 0.5) * scale


def run_together(*stages: Callable[[], None], runner: pyneat.ModelRunner) -> None:
    """Run each stage on its own thread. The first failure ends the runner's input, which unblocks a stage waiting
    to push, and is raised once all stages stop. Each stage waits in Core with the GIL released."""
    errors: list[BaseException] = []

    def run(stage: Callable[[], None]) -> None:
        try:
            stage()
        except BaseException as error:
            errors.append(error)
            runner.close_input()

    threads = [threading.Thread(target=run, args=(stage,), name=stage.__name__) for stage in stages]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]


def core_report(latencies: list[float], throughput: Throughput) -> pyneat.BenchmarkReport:
    """The whole model's per-frame latencies in seconds and its throughput pass as Core's benchmark report."""
    benchmark = pyneat.BenchmarkReport()
    benchmark.latency_ms = float(np.mean(latencies) * 1000)
    benchmark.latency_p50_ms = float(np.percentile(latencies, 50) * 1000)
    benchmark.latency_p95_ms = float(np.percentile(latencies, 95) * 1000)
    benchmark.latency_p99_ms = float(np.percentile(latencies, 99) * 1000)
    benchmark.fps = throughput.fps
    benchmark.throughput_duration_ms = throughput.seconds * 1000
    benchmark.throughput_samples = throughput.frames

    return benchmark


def save_report(
    output: Path,
    latencies: list[float],
    throughput: Throughput,
    models: dict[str, pyneat.Model],
    components: dict[str, model_report.Report],
    *,
    workload: str,
) -> None:
    report = model_report.from_performance(
        core_report(latencies, throughput),
        models,
        workload=workload,
        telemetry=throughput.telemetry,
        components=components,
    )
    report.save(output)


def parse_args(argv: list[str] | None, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=path, for each component")
    parser.add_argument("--dataset", required=True, help="davis-2017-val=<extracted davis directory>")
    parser.add_argument("--output", required=True, help="directory for model-report.json")
    # The benchmark runner passes the package's resources, here only the license. The benchmark reads none of them.
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)
    dataset_id, _, directory = args.dataset.partition("=")
    if dataset_id != "davis-2017-val" or not directory:
        parser.error("--dataset must be davis-2017-val=<extracted directory>")

    args.dataset_id = dataset_id
    args.dataset_dir = Path(directory)
    return args


def parse_mpks(values: list[str], components: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(mpks) != len(values) or set(mpks) != set(components) or not all(mpks.values()):
        raise SystemExit(f"--mpk must name exactly <component>=<path> for {', '.join(components)}")
    return {name: Path(mpks[name]) for name in components}
