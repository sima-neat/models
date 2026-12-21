r"""Measure SigLIP 2 ViT-B/16's image and text encoders separately, each from its own input to its embedding.

The image encoder takes one seeded ImageNet validation image in a 1280x720 frame. The text encoder takes one prompt.
Both run one prediction at a time through the class's public methods, so their CPU steps are timed. Each has its own
throughput, latency and telemetry. Core then gives each encoder's MLA statistics.

Set up the DevKit shell as in step 7 of docs/getting-started.md, with requirements-performance.txt installed.
Run from /media/nvme/neat-tests/siglip2_vit_b_16.

    build=build/siglip2_vit_b_16/w8a16
    ~/pyneat/bin/python models/siglip2_vit_b_16/scripts/performance.py \
        --mpk image_encoder=$build/image_encoder/siglip2_vit_b_16_w8a16_image_encoder_mpk.tar.gz \
        --mpk text_encoder=$build/text_encoder/siglip2_vit_b_16_w8a16_text_encoder_mpk.tar.gz \
        --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
        --output results/performance

It writes results/performance/model-report.json, with each encoder's measurements, image_encoder-benchmark-report.json
and text_encoder-benchmark-report.json, beside it. For another build profile, replace w8a16 in the paths.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import model_report
import numpy as np
from inference import Siglip2VitB16
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package, runtime_directory
from model_report.pipeline import benchmark_pipeline

COMPONENTS = ("image_encoder", "text_encoder")
VALIDATION_SPLIT = "val2012"
# The first prompt of the accuracy stage's text check.
TEXT_PROMPT = "itap of a goldfish."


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
    """Choose a reproducible val2012 image and letterbox it into a 720p frame."""
    images = sorted((dataset / VALIDATION_SPLIT).glob("*.JPEG"))
    if not images:
        raise SystemExit(f"{dataset} has no images under {VALIDATION_SPLIT}/")

    path = random.Random(0).choice(images)
    frame = letterbox_to_720p(read_rgb(path))

    return path, frame


def benchmark(model: Siglip2VitB16, frame: np.ndarray, image_name: str) -> model_report.Report:
    """Measure image to embedding and text to embedding, one after the other."""
    image_encoder = benchmark_pipeline(
        lambda: model.encode_image(frame),
        model.image_encoder,
        close=model.close,
        component="image_encoder",
        inputs=model.image_inputs(frame),
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame; half-pixel bilinear resize to 256x256 without "
            "antialiasing and center crop on the CPU, scaling to -1 to 1 in Neat, image encoder, and its 768-value "
            "embedding normalized on the CPU. Not timed: CPU image decoding, 720p letterboxing and cosine scoring."
        ),
    )
    text_encoder = benchmark_pipeline(
        lambda: model.encode_text([TEXT_PROMPT]),
        model.text_encoder,
        close=model.close,
        component="text_encoder",
        inputs=model.text_inputs(TEXT_PROMPT),
        workload=(
            f"one prompt ({TEXT_PROMPT!r}) padded to {model.CONTEXT_TOKENS} tokens; lowercasing, tokenization and "
            "token lookup on the CPU, text encoder, and its 768-value embedding normalized on the CPU. "
            "Not timed: loading the tokenizer and token table, and cosine scoring."
        ),
    )

    return model_report.from_component_performance({"image_encoder": image_encoder, "text_encoder": text_encoder})


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    mpks = parse_mpks(args.mpk)
    image_path, frame = load_inputs(args.dataset_dir)

    text_assets = runtime_directory(
        mpks["text_encoder"], args.resources, component="text_encoder", folder="text_encoder", marker="tokenizer.json"
    )

    with (
        model_package("siglip2_vit_b_16", mpks, {"text_encoder": text_assets}) as model_package_dir,
        Siglip2VitB16(model_package_dir) as model,
    ):
        # The class's output checks stop the stage before timing if either encoder fails.
        text_embeddings = model.encode_text([TEXT_PROMPT])
        model.infer(frame, text_embeddings)
        model.close()

        report = benchmark(model, frame, f"{args.dataset_id} {image_path.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
