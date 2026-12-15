"""Benchmark ACT ALOHA transfer cube with Neat Core on one fixed observation and save its report.

The model takes the camera frame as float32 pixel values from 0 to 255, channels last, and the 14 joint positions,
and normalizes both itself, so Neat only casts and tessellates the tensors. The observation is a seeded 480x640
frame and the training data's mean joint state; the MLA's work does not depend on the values. Core's benchmark times
the Model on these tensors.
"""

from __future__ import annotations

import argparse

import model_report
import numpy as np
import pyneat

FRAME_SHAPE = (1, 480, 640, 3)
# The normalizer's observation.state mean, so the policy sees the arms in an ordinary pose.
STATE = [
    -0.00740269, -0.631877, 1.03566, -0.0502722, -0.461992, -0.074675, 0.474676,
    -0.0361544, -0.332034, 0.903893, -0.220608, -0.310116, -0.234845, 0.684241,
]
SEED = 0


def observation() -> list[np.ndarray]:
    """The frame and the state in the MPK's input order and shapes."""
    frame = np.random.default_rng(SEED).integers(0, 256, FRAME_SHAPE, dtype=np.uint8)
    return [frame.astype(np.float32), np.asarray(STATE, np.float32).reshape(1, 1, 1, len(STATE))]


def tensor_options() -> pyneat.ModelOptions:
    """The inputs are already in the model's layout and range: Neat only casts and tessellates them."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Tensor
    options.preprocess.resize.enable = pyneat.AutoFlag.Off
    options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
    options.preprocess.normalize.enable = pyneat.AutoFlag.Off
    return options


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", required=True, help="compiled model archive")
    parser.add_argument("--output", required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args()

    model = pyneat.Model(args.mpk, tensor_options())
    # Request 1000 samples and a 60 s minimum measurement duration.
    benchmark_options = pyneat.BenchmarkOptions()
    benchmark_options.num_samples = 1000
    benchmark_options.min_duration_ms = 60000
    benchmark_options.include_mla_layer_stats = True
    benchmark_options.include_mla_stage_stats = True
    benchmark_options.inputs = [pyneat.Tensor.from_numpy(value, copy=True) for value in observation()]
    report = model_report.from_performance(
        model.benchmark(benchmark_options),
        {"model": model},
        workload=(
            "one seeded 480x640 RGB frame as float32 pixel values and the training data's mean joint state; "
            "Not timed: turning a uint8 camera frame into float32"
        ),
    )
    report.save(args.output)


if __name__ == "__main__":
    main()
