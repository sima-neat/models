r"""Benchmark one compiled DINOv3 ViT-H+/16 MPK with Neat Core on a fixed 720p scene and save its report.

The model declares no accuracy dataset, so the script builds its own input: a seeded outdoor scene, a sky-to-field
gradient with soft shapes and sensor noise, the same on every run. Core times the model from that scene's RGB pixels to
the class and patch embeddings. Neat resizes and normalizes the scene inside the measurement.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/dinov3_vit_h_plus_16.

    ~/pyneat/bin/python models/dinov3_vit_h_plus_16/scripts/performance.py \
        --mpk build/dinov3_vit_h_plus_16/w16a16/model/dinov3_vit_h_plus_16_w16a16_mpk.tar.gz \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

# Copied from models/dinov3_vit_s_16/scripts/performance.py

from __future__ import annotations

import argparse
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import Dinov3VitHPlus16
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    # The benchmark runner passes the package's resources, here only the license. The benchmark reads none of them.
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")

    return parser.parse_args(argv)


def scene() -> np.ndarray:
    """A fixed 1280x720 RGB frame: sky above a field, with seeded soft shapes and mild noise."""
    rng = np.random.default_rng(0)
    rows = np.linspace(0.0, 1.0, FRAME_HEIGHT, dtype=np.float32)[:, None, None]
    sky = np.asarray([120, 170, 230], np.float32) * (1.0 - 0.35 * rows)
    field = np.asarray([70, 130, 60], np.float32) * (1.25 - 0.5 * rows)
    frame = np.where(rows < 0.55, sky, field) * np.ones((1, FRAME_WIDTH, 1), np.float32)

    ys, xs = np.mgrid[0:FRAME_HEIGHT, 0:FRAME_WIDTH].astype(np.float32)
    for _ in range(12):
        x, y = rng.uniform(0, FRAME_WIDTH), rng.uniform(0, FRAME_HEIGHT)
        radius, colour = rng.uniform(30, 140), rng.uniform(20, 235, 3).astype(np.float32)
        weight = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * radius**2))[..., None]
        frame = frame * (1 - weight) + colour * weight

    frame += rng.normal(0.0, 3.0, frame.shape).astype(np.float32)

    return np.clip(frame, 0, 255).astype(np.uint8)


def benchmark(embedder: Dinov3VitHPlus16, frame: np.ndarray) -> model_report.Report:
    """Measure the configured model on the scene after the prediction's runner closes."""
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [embedder.frame_tensor(frame)]

    workload = (
        f"a fixed {FRAME_WIDTH}x{FRAME_HEIGHT} RGB outdoor scene the script builds, Neat preprocessing (antialiased "
        "bilinear stretch to 224x224, ImageNet normalization), DINOv3 ViT-H+/16 returning its class and patch "
        "embeddings. Not timed: building the scene, copying the embeddings to NumPy and validating them."
    )

    return model_report.from_performance(
        embedder.model.benchmark(options),
        {"model": embedder.model},
        workload=workload,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    frame = scene()

    with model_package("dinov3_vit_h_plus_16", {"model": args.mpk}) as model_package_dir:
        with Dinov3VitHPlus16(model_package_dir) as embedder:
            # The class's output checks stop the stage before timing if the runner fails.
            embedder.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(embedder, frame)

    report.save(args.output)


if __name__ == "__main__":
    main()
