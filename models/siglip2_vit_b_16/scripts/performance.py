r"""Measure SigLIP 2 ViT-B/16's image and text encoders separately with Neat's benchmark API.

Core times each encoder on its own input: one seeded ImageNet validation image prepared on the CPU with the accuracy
transform, and one prompt's token embeddings. The CPU transform is not timed, and the script prints its mean time
separately.

Set up the DevKit shell as in step 7 of docs/getting-started.md, with requirements-performance.txt installed.
Run from /media/nvme/neat-tests/siglip2_vit_b_16.

    build=build/siglip2_vit_b_16/w8a16
    ~/pyneat/bin/python models/siglip2_vit_b_16/scripts/performance.py \
        --mpk image_encoder=$build/image_encoder/siglip2_vit_b_16_w8a16_image_encoder_mpk.tar.gz \
        --mpk text_encoder=$build/text_encoder/siglip2_vit_b_16_w8a16_text_encoder_mpk.tar.gz \
        --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
        --output results/performance

It writes results/performance/model-report.json, with each encoder's Core report, image_encoder-benchmark-report.json
and text_encoder-benchmark-report.json, beside it. For another build profile, replace w8a16 in the paths.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import Siglip2VitB16
from model_inputs.frame import read_rgb
from model_inputs.package import model_package, runtime_directory

COMPONENTS = ("image_encoder", "text_encoder")
VALIDATION_SPLIT = "val2012"
# The first prompt of the accuracy stage's text check.
TEXT_PROMPT = "itap of a goldfish."
# Enough calls for a stable mean of a step that takes milliseconds.
TRANSFORM_RUNS = 100


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=<path>, for each component")
    parser.add_argument("--dataset", required=True, help="imagenet-2012-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument(
        "--resources", type=Path, help="package root; text_encoder/tokenizer.json defaults to the MPK location"
    )
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be imagenet-2012-val=<extracted directory>")

    dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_id = dataset_id
    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(values) != len(COMPONENTS) or set(mpks) != set(COMPONENTS) or not all(mpks.values()):
        raise SystemExit("--mpk must name exactly image_encoder=<path> and text_encoder=<path>")

    return {name: Path(path) for name, path in mpks.items()}


def load_inputs(dataset: Path) -> tuple[Path, np.ndarray]:
    """One val2012 image, chosen with a fixed seed so every run measures the same input, as HWC uint8 RGB."""
    images = sorted((dataset / VALIDATION_SPLIT).glob("*.JPEG"))
    if not images:
        raise SystemExit(f"{dataset} has no images under {VALIDATION_SPLIT}/")

    path = random.Random(0).choice(images)

    return path, read_rgb(path)


def transform_ms(image: np.ndarray) -> float:
    """Mean CPU time of the accuracy transform on one image, which the image encoder's measurement excludes."""
    started = time.perf_counter()
    for _ in range(TRANSFORM_RUNS):
        Siglip2VitB16.prepare_image(image)

    return (time.perf_counter() - started) * 1000 / TRANSFORM_RUNS


def benchmark_options(inputs: list) -> pyneat.BenchmarkOptions:
    options = pyneat.BenchmarkOptions()
    options.inputs = inputs
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True

    return options


def benchmark(model: Siglip2VitB16, image: np.ndarray, image_name: str) -> model_report.Report:
    """Measure each encoder alone after the prediction's runners close."""
    height, width = image.shape[:2]
    inputs = {"image_encoder": model.image_inputs(image), "text_encoder": model.text_inputs(TEXT_PROMPT)}

    workloads = {
        "image_encoder": (
            f"{image_name}, {width}x{height} RGB prepared on the CPU as float32 224x224x3: half-pixel bilinear "
            "resize to 256x256 without antialiasing, center crop and values from -1 to 1; input quantization, image "
            "encoder returning its 768-value embedding and tensor conversions. "
            "Not timed: image decoding, the CPU resize, crop and normalization, embedding normalization and cosine "
            "scoring."
        ),
        "text_encoder": (
            f"One prompt ({TEXT_PROMPT!r}) padded to {Siglip2VitB16.CONTEXT_TOKENS} tokens; prepared FP32 token "
            "embeddings, text encoder with a pooled 768-value output and tensor conversions. "
            "Not timed: CPU lowercasing, tokenization and token lookup, and normalization."
        ),
    }

    reports = {}
    for name in COMPONENTS:
        component = getattr(model, name)
        result = component.benchmark(benchmark_options(inputs[name]))
        reports[name] = model_report.from_performance(result, {name: component}, workload=workloads[name])
        print(f"{name}: {result.fps:.1f} inferences/s, mean latency {result.latency_ms:.2f} ms", flush=True)

    return model_report.from_component_performance(reports)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    mpks = parse_mpks(args.mpk)
    image_path, image = load_inputs(args.dataset_dir)

    text_assets = runtime_directory(
        mpks["text_encoder"], args.resources, component="text_encoder", folder="text_encoder", marker="tokenizer.json"
    )

    # Keep the package available until the last timed component has run.
    with model_package("siglip2_vit_b_16", mpks, {"text_encoder": text_assets}) as model_package_dir:
        with Siglip2VitB16(model_package_dir) as model:
            text_embeddings = model.encode_text([TEXT_PROMPT])
            model.infer(image, text_embeddings)

        # The runners are closed. Core can benchmark each encoder while the package is still available.
        report = benchmark(model, image, f"{args.dataset_id} {image_path.name}")

    print(f"CPU transform: {transform_ms(image):.2f} ms per image, mean of {TRANSFORM_RUNS} runs", flush=True)
    report.save(args.output)


if __name__ == "__main__":
    main()
