"""Benchmark CLIP ViT-B/16's image and text encoders separately with Neat Core and save the report.

See docs/getting-started.md for DevKit setup and commands.
"""

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import ClipVitB16
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, load_frame
from model_inputs.package import model_package, runtime_directory
from model_report.performance import parse_mpks, parse_multi_performance_args

COMPONENTS = ("image_encoder", "text_encoder")
VALIDATION_SPLIT = "val2012"
# The first prompt of the accuracy stage's text probe.
TEXT_PROMPT = "a photo of a tench."


def benchmark(model: pyneat.Model, component: str, inputs: list[pyneat.Tensor], workload: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = inputs

    return model_report.from_performance(model.benchmark(options), {component: model}, workload=workload)


def benchmark_encoders(clip: ClipVitB16, frame: np.ndarray, image_name: str) -> model_report.Report:
    image_encoder = benchmark(
        clip.image_encoder,
        "image_encoder",
        clip.image_inputs(frame),
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, {clip.IMAGE_SIZE}x{clip.IMAGE_SIZE} crop, CLIP "
            f"normalization in Neat, image encoder, {clip.EMBEDDING_SIZE}-value embedding. Not timed: CPU image "
            f"decoding, 720p letterboxing, bicubic resize of the shorter side to {clip.IMAGE_SIZE} and center crop, "
            "copying the embedding to NumPy, validating and normalizing it, and cosine scoring."
        ),
    )
    text_encoder = benchmark(
        clip.text_encoder,
        "text_encoder",
        clip.text_inputs(TEXT_PROMPT),
        workload=(
            f"token embeddings of one prompt ({TEXT_PROMPT!r}) padded to {clip.CONTEXT_TOKENS} tokens, text encoder, "
            f"{clip.EMBEDDING_SIZE} values per token. Not timed: CPU tokenization and token lookup, copying the output "
            "to NumPy, selecting the end-of-text row, validating and normalizing it, and cosine scoring."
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

    with model_package("clip_vit_b_16", mpks, {"text_encoder": text_assets}) as model_package_dir:
        with ClipVitB16(model_package_dir) as clip:
            # The class's output checks stop the stage before timing if either encoder fails.
            clip.infer(frame, clip.encode_text([TEXT_PROMPT]))

        # Both runners are closed. Core can benchmark the encoders while their package is still available.
        report = benchmark_encoders(clip, frame, f"{args.dataset_id} {image_path.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
