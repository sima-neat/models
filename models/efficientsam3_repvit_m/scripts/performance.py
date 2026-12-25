"""Benchmark EfficientSAM3 RepViT-M's text encoder and image model separately with Neat Core.

See docs/getting-started.md for DevKit setup and benchmark commands.
"""

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import Efficientsam3RepvitM, PromptEmbedding
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, load_frame
from model_inputs.package import model_package, runtime_directory
from model_report.performance import parse_mpks, parse_multi_performance_args

COMPONENTS = ("text_encoder", "image_model")
VALIDATION_SPLIT = "val2017"
PROMPT = "person"


def benchmark(model: pyneat.Model, component: str, inputs: list[pyneat.Tensor], workload: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = inputs

    return model_report.from_performance(model.benchmark(options), {component: model}, workload=workload)


def benchmark_components(
    model: Efficientsam3RepvitM, frame: np.ndarray, image_name: str, prompt_embedding: PromptEmbedding
) -> model_report.Report:
    text_encoder = benchmark(
        model.text_encoder,
        "text_encoder",
        model.text_inputs(PROMPT),
        workload=(
            f"one prompt ({PROMPT!r}) as {model.CONTEXT_TOKENS} one-hot token rows, text encoder, "
            f"{model.CONTEXT_TOKENS}x{model.EMBEDDING_SIZE} features. Not timed: CPU tokenization, copying the "
            "features to NumPy, and packing them with the token mask."
        ),
    )
    image_model = benchmark(
        model.image_model,
        "image_model",
        model.image_inputs(frame, prompt_embedding),
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, already stretched to "
            f"{model.IMAGE_SIZE}x{model.IMAGE_SIZE} and scaled to -1 to 1, with one encoded prompt ({PROMPT!r}), image "
            f"model, {model.QUERIES} boxes, scores and {model.MASK_SIZE}x{model.MASK_SIZE} masks. Not timed: CPU image "
            "decoding, 720p letterboxing, resize and scaling, and restoring boxes and masks to the frame."
        ),
    )

    return model_report.from_component_performance({"text_encoder": text_encoder, "image_model": image_model})


def main(argv: list[str] | None = None) -> None:
    args = parse_multi_performance_args(__doc__, argv)
    mpks = parse_mpks(args.mpk, COMPONENTS)
    image_path, frame = load_frame(args.dataset_dir, VALIDATION_SPLIT)

    tokenizer = runtime_directory(
        mpks["text_encoder"], args.resources, component="text_encoder", folder="tokenizer", marker="tokenizer.json"
    )

    with model_package("efficientsam3_repvit_m", mpks, {"tokenizer": tokenizer}) as model_package_dir:
        with Efficientsam3RepvitM(model_package_dir) as model:
            # The class's output checks stop the stage before timing if either component fails.
            prompt_embedding = model.encode_prompt(PROMPT)
            model.infer(frame, prompt_embedding)

        # Both runners are closed. Core can benchmark the components while their package is still available.
        report = benchmark_components(model, frame, f"{args.dataset_id} {image_path.name}", prompt_embedding)

    report.save(args.output)


if __name__ == "__main__":
    main()
