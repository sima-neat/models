"""Benchmark one compiled BlazePose GHUM Heavy 3D MPK on a COCO image and save its report."""

import argparse
import json
import random
from pathlib import Path

import model_report
import pyneat
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb

ANNOTATIONS = "annotations/person_keypoints_val2017.json"
IMAGES = "val2017"


def sample_image(dataset: Path) -> Path:
    """One val2017 image with a labelled person, as accuracy scores, chosen with a fixed seed so every run measures
    the same input."""
    coco = json.loads((dataset / ANNOTATIONS).read_text(encoding="utf-8"))
    labelled = sorted({annotation["image_id"] for annotation in coco["annotations"] if annotation["num_keypoints"]})
    if not labelled:
        raise SystemExit(f"{dataset / ANNOTATIONS} labels no person keypoints")
    file_names = {record["id"]: record["file_name"] for record in coco["images"]}
    return dataset / IMAGES / file_names[random.Random(0).choice(labelled)]


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mpk", required=True, help="compiled model archive")
parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
parser.add_argument("--output", required=True, help="directory for model-report.json")
parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
args = parser.parse_args()
dataset_id, dataset_dir = args.dataset.split("=", 1)
image = sample_image(Path(dataset_dir))

options = pyneat.ModelOptions()
# Neat stretches the frame to 256x256, scales pixels to [0, 1], quantizes and tessellates it inside the measured
# pipeline.
options.preprocess.kind = pyneat.InputKind.Image
# Size Neat's input buffers for the benchmark frame, not the 1920x1080 default.
options.preprocess.input_max_width = FRAME_WIDTH
options.preprocess.input_max_height = FRAME_HEIGHT
options.preprocess.resize.mode = pyneat.ResizeMode.Stretch
options.preprocess.resize.enable = pyneat.AutoFlag.On
# The default mean 0 and stddev 1, marked explicit, turn normalization on: pixels / 255.
options.preprocess.normalize.has_explicit_stats = True
model = pyneat.Model(args.mpk, options)
# Request 1000 samples and a 60 s minimum measurement duration.
benchmark_options = pyneat.BenchmarkOptions()
benchmark_options.num_samples = 1000
benchmark_options.min_duration_ms = 60000
benchmark_options.include_mla_layer_stats = True
benchmark_options.include_mla_stage_stats = True
frame = letterbox_to_720p(read_rgb(image))
benchmark_options.inputs = [pyneat.Tensor.from_numpy(frame, copy=True, image_format=pyneat.PixelFormat.RGB)]
report = model_report.from_performance(
    model.benchmark(benchmark_options),
    {"model": model},
    workload=(
        f"{dataset_id} {image.name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing stretched to "
        "the 256x256 model input and pixels / 255 (the whole frame, not a person crop), raw landmark, pose logit and "
        "world landmark outputs (no Neat decoder handles them)"
    ),
)
report.save(args.output)
