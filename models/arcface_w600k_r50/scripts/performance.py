"""Benchmark one compiled ArcFace W600K R50 MPK with Neat Core on a fixed 720p frame and save its report.

The model declares no accuracy dataset yet, so the script builds its own input: a seeded frame holding a flat
face-like oval on a plain background, with sensor noise, the same on every run. Neat stretches the frame to the
112x112 model input; an application passes an aligned face crop instead.
"""

import argparse

import model_report
import numpy as np
import pyneat

FRAME_WIDTH, FRAME_HEIGHT = 1280, 720


def scene() -> np.ndarray:
    """A fixed 1280x720 RGB frame: a face-like oval with two eyes and a mouth on a plain background, plus noise."""
    rng = np.random.default_rng(0)
    frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), [200, 205, 212], np.float32)
    ys, xs = np.mgrid[0:FRAME_HEIGHT, 0:FRAME_WIDTH].astype(np.float32)
    centre_x, centre_y = FRAME_WIDTH / 2, FRAME_HEIGHT / 2
    face = ((xs - centre_x) / 180) ** 2 + ((ys - centre_y) / 240) ** 2 <= 1
    frame[face] = [188, 135, 104]
    for feature_x, feature_y, radius in ((centre_x - 70, centre_y - 60, 18), (centre_x + 70, centre_y - 60, 18)):
        frame[(xs - feature_x) ** 2 + (ys - feature_y) ** 2 <= radius**2] = [30, 30, 30]
    mouth = (np.abs(xs - centre_x) <= 60) & (np.abs(ys - (centre_y + 100)) <= 10)
    frame[mouth] = [120, 50, 50]
    frame += rng.normal(0.0, 3.0, frame.shape).astype(np.float32)
    return np.clip(frame, 0, 255).astype(np.uint8)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mpk", required=True, help="compiled model archive")
parser.add_argument("--output", required=True, help="directory for model-report.json")
# The benchmark runner passes every model's resources; this model has none, and the benchmark reads none.
parser.add_argument("--resources", help="directory holding the package's resources (unused)")
args = parser.parse_args()

options = pyneat.ModelOptions()
# Neat resizes, normalizes, quantizes and tessellates the frame inside the measured pipeline.
options.preprocess.kind = pyneat.InputKind.Image
# Size Neat's input buffers for the benchmark frame, not the 1920x1080 default.
options.preprocess.input_max_width = FRAME_WIDTH
options.preprocess.input_max_height = FRAME_HEIGHT
options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
options.preprocess.resize.enable = pyneat.AutoFlag.On
# The model expects pixels / 127.5 - 1: mean and std 0.5 of the 0-to-1 pixel, which explicit statistics set and
# turn on. Same as calibration.MEAN and calibration.STD.
options.preprocess.normalize.mean = [0.5, 0.5, 0.5]
options.preprocess.normalize.stddev = [0.5, 0.5, 0.5]
options.preprocess.normalize.has_explicit_stats = True
model = pyneat.Model(args.mpk, options)
# Request 1000 samples and a 60 s minimum measurement duration.
benchmark_options = pyneat.BenchmarkOptions()
benchmark_options.num_samples = 1000
benchmark_options.min_duration_ms = 60000
benchmark_options.include_mla_layer_stats = True
benchmark_options.include_mla_stage_stats = True
benchmark_options.inputs = [pyneat.Tensor.from_numpy(scene(), copy=True, image_format=pyneat.PixelFormat.RGB)]
report = model_report.from_performance(
    model.benchmark(benchmark_options),
    {"model": model},
    workload=(
        f"a seeded synthetic face-like {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, "
        "Neat preprocessing stretched to the 112x112 model input"
    ),
)
report.save(args.output)
