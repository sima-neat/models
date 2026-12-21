"""Benchmark SigLIP 2 ViT-B/16's image and text encoders separately with Neat Core and save the report.

See docs/getting-started.md for DevKit setup and commands.
"""

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import Siglip2VitB16
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, load_frame
from model_inputs.package import model_package, runtime_directory
from model_report.performance import parse_mpks, parse_multi_performance_args

COMPONENTS = ("image_encoder", "text_encoder")
VALIDATION_SPLIT = "val2012"
# The first prompt of the accuracy stage's text check.
TEXT_PROMPT = "itap of a goldfish."


def benchmark(model: pyneat.Model, component: str, inputs: list[pyneat.Tensor], workload: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = inputs

    return model_report.from_performance(model.benchmark(options), {component: model}, workload=workload)


def benchmark_encoders(siglip2: Siglip2VitB16, frame: np.ndarray, image_name: str) -> model_report.Report:
    image_encoder = benchmark(
        siglip2.image_encoder,
        "image_encoder",
        siglip2.image_inputs(frame),
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, {siglip2.IMAGE_SIZE}x{siglip2.IMAGE_SIZE} "
            f"crop, scaling to -1 to 1 in Neat, image encoder, {siglip2.EMBEDDING_SIZE}-value embedding. Not timed: "
            f"CPU image decoding, 720p letterboxing, bilinear resize to {siglip2.RESIZE_SIZE}x{siglip2.RESIZE_SIZE} "
            "without antialiasing and center crop, copying the embedding to NumPy, validating and normalizing it, and "
            "cosine scoring."
        ),
    )
    text_encoder = benchmark(
        siglip2.text_encoder,
        "text_encoder",
        siglip2.text_inputs(TEXT_PROMPT),
        workload=(
            f"token embeddings of one prompt ({TEXT_PROMPT!r}) padded to {siglip2.CONTEXT_TOKENS} tokens, text "
            f"encoder, {siglip2.EMBEDDING_SIZE}-value embedding. Not timed: CPU lowercasing, tokenization and token "
            "lookup, copying the embedding to NumPy, validating and normalizing it, and cosine scoring."
        ),
    )

    return model_report.from_component_performance({"image_encoder": image_encoder, "text_encoder": text_encoder})


def main(argv: list[str] | None = None) -> None:
    args = parse_multi_performance_args(__doc__, argv)
    mpks = parse_mpks(args.mpk, COMPONENTS)
    image_path, frame = load_frame(args.dataset_dir, VALIDATION_SPLIT, pattern="*.JPEG")

    text_assets = runtime_directory(
        mpks["text_encoder"], args.resources, component="text_encoder", folder="text_encoder", marker="tokenizer.json"
    )

    with model_package("siglip2_vit_b_16", mpks, {"text_encoder": text_assets}) as model_package_dir:
        with Siglip2VitB16(model_package_dir) as siglip2:
            # The class's output checks stop the stage before timing if either encoder fails.
            siglip2.infer(frame, siglip2.encode_text([TEXT_PROMPT]))

        # Both runners are closed. Core can benchmark the encoders while their package is still available.
        report = benchmark_encoders(siglip2, frame, f"{args.dataset_id} {image_path.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
