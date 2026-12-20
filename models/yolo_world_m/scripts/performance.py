r"""Measure YOLO-World M's BF16 text encoder and mixed-precision detector independently with Neat.

One text sample is one prepared 77-token prompt. One detector sample is the seeded COCO image prepared as 640x640 RGB,
with the prompt vectors and mask of the 80 COCO names prepared once. It includes input quantization and YOLOv8
BoxDecode/NMS at the inference defaults.

Set up the DevKit shell as in step 7 of docs/getting-started.md, with requirements-performance.txt installed.
Run from /media/nvme/neat-tests/yolo_world_m.

    build=build/yolo_world_m/w16a16_w8a8_mixed
    ~/pyneat/bin/python models/yolo_world_m/scripts/performance.py \
        --mpk text_encoder=$build/text_encoder/yolo_world_m_w16a16_w8a8_mixed_text_encoder_mpk.tar.gz \
        --mpk detector=$build/detector/yolo_world_m_w16a16_w8a8_mixed_detector_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/performance

It writes results/performance/model-report.json, with each component's Core report, text_encoder-benchmark-report.json
and detector-benchmark-report.json beside it.
"""

# Copied from models/yolo_world_s/scripts/performance.py

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import PromptEmbeddings, YoloWorldM
from model_inputs.frame import read_rgb
from model_inputs.package import model_package, runtime_directory

ANNOTATIONS = "annotations/instances_val2017.json"
IMAGES = "val2017"
COMPONENTS = ("text_encoder", "detector")
TEXT_PROMPT = "person"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=<path>; text_encoder and detector")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", type=Path, help="package root; prompt_assets default to the MPK location")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be coco-2017-val=<extracted directory>")

    dataset_id, directory = args.dataset.split("=", 1)
    if dataset_id != "coco-2017-val":
        parser.error("expected coco-2017-val")

    args.dataset_id = dataset_id
    args.dataset_dir = Path(directory)

    return args


def parse_mpks(values: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(values) != len(COMPONENTS) or set(mpks) != set(COMPONENTS) or not all(mpks.values()):
        raise SystemExit("--mpk must name exactly text_encoder=<path> and detector=<path>")

    return {name: Path(path) for name, path in mpks.items()}


def load_inputs(dataset: Path) -> tuple[list[str], Path, np.ndarray]:
    """The 80 COCO names in category-ID order, and one val2017 RGB image chosen with a fixed seed."""
    annotations = json.loads((dataset / ANNOTATIONS).read_text())
    categories = sorted(annotations["categories"], key=lambda item: item["id"])
    if len(categories) != YoloWorldM.PROMPT_SLOTS:
        raise SystemExit(f"expected {YoloWorldM.PROMPT_SLOTS} COCO categories, found {len(categories)}")

    record = random.Random(0).choice(sorted(annotations["images"], key=lambda item: item["id"]))
    image_path = dataset / IMAGES / record["file_name"]
    names = [item["name"] for item in categories]

    return names, image_path, read_rgb(image_path)


def benchmark_options(inputs: list) -> pyneat.BenchmarkOptions:
    options = pyneat.BenchmarkOptions()
    options.inputs = inputs
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True

    options.original_width = YoloWorldM.IMAGE_SIZE
    options.original_height = YoloWorldM.IMAGE_SIZE
    options.resize_mode = pyneat.ResizeMode.Letterbox

    return options


def benchmark(
    model: YoloWorldM, image_rgb: np.ndarray, image_name: str, prompt_embeddings: PromptEmbeddings
) -> model_report.Report:
    """Measure each component separately after the prediction's runners close."""
    image, _ = model.prepare_image(image_rgb)
    inputs = {
        "text_encoder": model.text_inputs(TEXT_PROMPT),
        "detector": model.detector_inputs(image, prompt_embeddings),
    }

    workloads = {
        "text_encoder": (
            f"One prepared prompt ({TEXT_PROMPT!r}), {YoloWorldM.CONTEXT_TOKENS}-token context; BF16 transformer, "
            "EOS pooling, projection and L2 normalization; FP32-to-BF16 input cast included. "
            "Not timed: CPU tokenization and token lookup."
        ),
        "detector": (
            f"{image_name}, prepared 640x640 RGB /255, {YoloWorldM.PROMPT_SLOTS} prepared BF16 CLIP vectors "
            f"for the COCO names, all slots active; input quantization, detector, YOLOv8 GroupedByRoleProbability "
            f"BoxDecode, top {model.top_k} above {model.score_threshold}, NMS {model.iou_threshold}. "
            "Not timed: CPU image letterbox and /255, prompt encoding, unpacking detections and mapping them to the "
            "source image."
        ),
    }

    reports = {}
    for name in COMPONENTS:
        component = getattr(model, name)
        options = benchmark_options(inputs[name])
        result = component.benchmark(options)
        reports[name] = model_report.from_performance(result, {name: component}, workload=workloads[name])

    return model_report.from_component_performance(reports)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    mpks = parse_mpks(args.mpk)

    names, image_path, image_rgb = load_inputs(args.dataset_dir)

    runtime_dirs = {
        "prompt_assets": runtime_directory(
            mpks["text_encoder"],
            args.resources,
            component="text_encoder",
            folder="prompt_assets",
            marker="tokenizer.json",
        )
    }

    # Keep the package available until the last timed component has run.
    with model_package("yolo_world_m", mpks, runtime_dirs) as model_package_dir:
        with YoloWorldM(model_package_dir) as model:
            prompt_embeddings = model.encode_prompts(names)
            model.infer(image_rgb, prompt_embeddings)

        image_name = f"{args.dataset_id} {image_path.name}"
        report = benchmark(model, image_rgb, image_name, prompt_embeddings)

    report.save(args.output)


if __name__ == "__main__":
    main()
