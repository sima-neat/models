"""Benchmark one compiled SuperPoint MPK with Neat's SuperPoint decoder on an HPatches image and save its report."""

import argparse
import random
from pathlib import Path

import model_report
import pyneat
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb

SPLIT = "val"
TOP_K = 1000


def sample_image(dataset: Path) -> Path:
    """One hpatches-val image, chosen with a fixed seed so every run measures the same input."""
    images = sorted((dataset / SPLIT).glob("*/*.ppm"))
    if not images:
        raise SystemExit(f"{dataset} has no images under {SPLIT}/")
    return random.Random(0).choice(images)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mpk", required=True, help="compiled model archive")
parser.add_argument("--dataset", required=True, help="hpatches-val=<extracted directory>")
parser.add_argument("--output", required=True, help="directory for model-report.json")
parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
args = parser.parse_args()
dataset_id, dataset_dir = args.dataset.split("=", 1)
image = sample_image(Path(dataset_dir))

options = pyneat.ModelOptions()
# Neat stretches the frame to the 640x480 input, takes its red channel as the grayscale image and scales it to
# [0, 1], then quantizes and tessellates it, inside the measured pipeline. Neat's RGB to GRAY8 conversion keeps the
# red channel rather than mixing the three as SuperPoint's training did, so the keypoints differ from accuracy.py's.
options.preprocess.kind = pyneat.InputKind.Image
# Size Neat's input buffers for the benchmark frame, not the 1920x1080 default.
options.preprocess.input_max_width = FRAME_WIDTH
options.preprocess.input_max_height = FRAME_HEIGHT
options.preprocess.enable = pyneat.AutoFlag.On
options.preprocess.resize.enable = pyneat.AutoFlag.On
options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
options.preprocess.color_convert.enable = pyneat.AutoFlag.On
options.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.RGB
options.preprocess.color_convert.output_format = pyneat.PreprocessColorFormat.GRAY8
options.preprocess.normalize.enable = pyneat.AutoFlag.On
options.decode_type = pyneat.BoxDecodeType.SuperPoint
# The LightGlueV1 decode accuracy.py measures, at keypoints.py's upstream threshold, NMS radius and border, and the best
# 1000 keypoints. The values are repeated here because tests/test_model_report.py runs this script without its folder
# on the import path.
options.superpoint.profile = pyneat.SuperPointProfile.LightGlueV1
options.score_threshold = 0.005
options.superpoint.nms_radius = 4
options.superpoint.border_margin = 4
options.top_k = TOP_K
model = pyneat.Model(args.mpk, options)
# Request 1000 samples and a 60 s minimum measurement duration.
benchmark_options = pyneat.BenchmarkOptions()
benchmark_options.num_samples = 1000
benchmark_options.min_duration_ms = 60000
benchmark_options.include_mla_layer_stats = True
benchmark_options.include_mla_stage_stats = True
frame = letterbox_to_720p(read_rgb(image))
benchmark_options.inputs = [pyneat.Tensor.from_numpy(frame, copy=True, image_format=pyneat.PixelFormat.RGB)]
postprocess = model.info().selection.selected_post_kind
report = model_report.from_performance(
    model.benchmark(benchmark_options),
    {"model": model},
    workload=(
        f"{dataset_id} {image.parent.name}/{image.name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, "
        f"Neat preprocessing stretched to 640x480 and kept the red channel as grayscale, "
        f"SuperPoint decoder (LightGlueV1, top {TOP_K}), {postprocess} post-processing"
    ),
)
report.save(args.output)
# The MLA's own time per frame against the whole pipeline's, so the log shows which one limits the throughput.
stats = report.document["components"]["model"]
mla_ms = sum(stage["latency_us"] for stage in stats["mla_stage_stats"]["stages"]) / 1000
fps = report.document["metrics"]["throughput_fps"]
print(f"MLA {mla_ms:.2f} ms per frame over {len(stats['mla_stage_stats']['stages'])} stages; "
      f"pipeline {1000 / fps:.2f} ms per frame ({fps:.1f} FPS)")
for layer in sorted(stats["mla_layer_stats"]["layers"], key=lambda layer: -layer["latency_us"])[:8]:
    print(f"MLA layer {layer['name']}: {layer['latency_us'] / 1000:.3f} ms")
