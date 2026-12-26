"""Benchmark YOLOE-26-seg's text encoder, visual prompt encoder and detector separately with Neat Core.

See docs/getting-started.md for DevKit setup and benchmark commands.
"""

# Copied from models/yoloe_26s/scripts/performance.py.

from __future__ import annotations

from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import PromptEmbeddings, VisualPrompt, Yoloe26xSeg
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from model_report.performance import parse_mpks, parse_multi_performance_args
from utils.performance_helpers import load_inputs, prompt_runtime_dirs

MODEL_ID = Path(__file__).resolve().parents[1].name
COMPONENTS = ("text_encoder", "visual_prompt_encoder", "detector")
ANNOTATIONS = "annotations/instances_val2017.json"
IMAGES = "val2017"
TEXT_PROMPT = "person"


def example_box(frame: np.ndarray) -> tuple[float, float, float, float]:
    """The frame's center half, the example region the visual prompt encoder is timed on. Its time does not depend on
    the region: every cell is computed, the mask only weights them."""
    height, width = frame.shape[:2]

    return width / 4, height / 4, 3 * width / 4, 3 * height / 4


def benchmark_options(inputs: list[pyneat.Tensor]) -> pyneat.BenchmarkOptions:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = inputs

    return options


def benchmark_text_encoder(yoloe: Yoloe26xSeg) -> model_report.Report:
    model = yoloe.text_encoder
    options = benchmark_options(yoloe.text_inputs(TEXT_PROMPT))

    return model_report.from_performance(
        model.benchmark(options),
        {"text_encoder": model},
        workload=(
            f"one prompt ({TEXT_PROMPT!r}) as {yoloe.CONTEXT_TOKENS} token vectors, BF16 text encoder, one "
            f"{yoloe.EMBEDDING_SIZE}-value class embedding. Not timed: tokenization and token lookup on the CPU, and "
            "copying the embedding to NumPy, checking and normalizing it."
        ),
    )


def benchmark_visual_prompt_encoder(yoloe: Yoloe26xSeg, frame: np.ndarray, image_name: str) -> model_report.Report:
    model = yoloe.visual_prompt_encoder
    options = benchmark_options(yoloe.visual_inputs(frame, example_box(frame)))

    return model_report.from_performance(
        model.benchmark(options),
        {"visual_prompt_encoder": model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, already letterboxed to "
            f"{yoloe.IMAGE_SIZE}x{yoloe.IMAGE_SIZE} and scaled to [0, 1], with its center half as the example region "
            f"on the {yoloe.MASK_GRID}x{yoloe.MASK_GRID} grid; BF16 visual prompt encoder, one "
            f"{yoloe.EMBEDDING_SIZE}-value class embedding. Not timed: CPU image decoding, the CPU letterbox and "
            "scaling, marking the region, and copying the embedding to NumPy, checking and normalizing it."
        ),
    )


def benchmark_detector(
    yoloe: Yoloe26xSeg, frame: np.ndarray, image_name: str, prompt_embeddings: PromptEmbeddings
) -> model_report.Report:
    model = yoloe.detector
    image, _ = yoloe.prepare_image(frame)
    options = benchmark_options(yoloe.detector_inputs(image, prompt_embeddings))

    return model_report.from_performance(
        model.benchmark(options),
        {"detector": model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, already letterboxed to "
            f"{yoloe.IMAGE_SIZE}x{yoloe.IMAGE_SIZE} and scaled to [0, 1], with {len(prompt_embeddings.names)} "
            f"encoded COCO prompts; input quantization, detector, YOLO26 segmentation decoder with "
            f"{yoloe.MASK_SIZE}x{yoloe.MASK_SIZE} masks, top {yoloe.top_k} above {yoloe.score_threshold}, class-wise "
            f"NMS {yoloe.iou_threshold}. Not timed: CPU image decoding, both CPU letterboxes and scaling, prompt "
            "encoding, unpacking detections and masks, copying them to NumPy, validating them, mapping the boxes to "
            "the frame and restoring the masks to frame pixels."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_multi_performance_args(__doc__, argv)
    if args.dataset_id != "coco-2017-val":
        raise SystemExit("expected coco-2017-val")

    mpks = parse_mpks(args.mpk, COMPONENTS)

    names, image_path, frame = load_inputs(args.dataset_dir, ANNOTATIONS, IMAGES, Yoloe26xSeg.PROMPT_SLOTS)
    runtime_dirs = prompt_runtime_dirs(mpks, args.resources)

    with model_package(MODEL_ID, mpks, runtime_dirs) as model_package_dir:
        with Yoloe26xSeg(model_package_dir) as yoloe:
            # The class's output checks stop the stage before timing if any component fails.
            prompt_embeddings = yoloe.encode_prompts(names)
            yoloe.encode_prompts([VisualPrompt("example", frame, example_box(frame))])
            yoloe.infer(frame, prompt_embeddings)

        # The runners are closed. Core can benchmark each model while the package is still available.
        image_name = f"{args.dataset_id} {image_path.name}"
        reports = {
            "text_encoder": benchmark_text_encoder(yoloe),
            "visual_prompt_encoder": benchmark_visual_prompt_encoder(yoloe, frame, image_name),
            "detector": benchmark_detector(yoloe, frame, image_name, prompt_embeddings),
        }

    report = model_report.from_component_performance(reports)
    report.save(args.output)


if __name__ == "__main__":
    main()
