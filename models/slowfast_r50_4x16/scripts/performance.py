"""Benchmark one compiled SlowFast R50 4x16 MPK with Neat Core on a Kinetics-400 clip and save its report.

The model takes video clips, not images. Given --dataset kinetics-400-mini=<extracted directory>, the benchmark
repeats one random.Random(0) validation video's center view, which the CPU decodes and preprocesses once as
calibration.read_clip does. Core receives its slow and fast inputs, each with its frames stacked along the
height, on the tensor route, so each timed inference quantizes and tessellates both and runs the MPK.
"""

import argparse
import random
from pathlib import Path

import model_report
import pyneat
from calibration import VALIDATION_SPLIT, read_clip, split_names, stacked_pathways


def sample_video(dataset: Path) -> Path:
    """One validation video, chosen with a fixed seed so every run measures the same input."""
    if not dataset.is_dir():
        raise SystemExit(f"{dataset} is not an extracted dataset directory")
    return dataset / random.Random(0).choice(split_names(dataset, VALIDATION_SPLIT))


def tensor_options() -> pyneat.ModelOptions:
    """The inputs are preprocessed clips: Neat only quantizes and tessellates them."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Tensor
    options.preprocess.resize.enable = pyneat.AutoFlag.Off
    options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
    options.preprocess.normalize.enable = pyneat.AutoFlag.Off
    return options


def clip_tensors(video: Path) -> list[pyneat.Tensor]:
    """The video's slow and fast inputs, each (1, T*H, W, C) float32, in the MPK's input order."""
    return [
        pyneat.Tensor.from_numpy(value[None], copy=True, layout=pyneat.TensorLayout.HWC)
        for value in stacked_pathways(read_clip(video))
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="kinetics-400-mini=<extracted directory>")
    parser.add_argument("--output", required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args()
    dataset_id, dataset_dir = args.dataset.split("=", 1)
    video = sample_video(Path(dataset_dir))

    model = pyneat.Model(args.mpk, tensor_options())
    # Request 1000 samples and a 60 s minimum measurement duration.
    benchmark_options = pyneat.BenchmarkOptions()
    benchmark_options.num_samples = 1000
    benchmark_options.min_duration_ms = 60000
    benchmark_options.include_mla_layer_stats = True
    benchmark_options.include_mla_stage_stats = True
    benchmark_options.inputs = clip_tensors(video)
    report = model_report.from_performance(
        model.benchmark(benchmark_options),
        {"model": model},
        workload=(
            f"{dataset_id} {video.parent.name}/{video.name}: its center view, 32 frames for the fast pathway and "
            "4 for the slow one, decoded and preprocessed once on the CPU and passed on the tensor route"
        ),
    )
    report.save(args.output)
