"""Benchmark YOLO-World L's BF16 text encoder and detector separately with Neat Core.

See docs/getting-started.md for DevKit setup and benchmark commands.
"""

# Copied from models/yolo_world_s/scripts/performance.py

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import PromptEmbeddings, YoloWorldL
from model_report.performance import parse_mpks, parse_multi_performance_args
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, prompt_runtime_dirs

COMPONENTS = ("text_encoder", "detector")
ANNOTATIONS = "annotations/instances_val2017.json"
IMAGES = "val2017"
TEXT_PROMPT = "person"


def benchmark_options(inputs: list[pyneat.Tensor]) -> pyneat.BenchmarkOptions:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = inputs

    return options


def benchmark_text_encoder(yolo_world: YoloWorldL) -> model_report.Report:
    model = yolo_world.text_encoder
    options = benchmark_options(yolo_world.text_inputs(TEXT_PROMPT))

    return model_report.from_performance(
        model.benchmark(options),
        {"text_encoder": model},
        workload=(
            f"one prompt ({TEXT_PROMPT!r}) as {yolo_world.CONTEXT_TOKENS} token vectors, BF16 text encoder, one "
            f"{yolo_world.EMBEDDING_SIZE}-value vector. Not timed: tokenization and token lookup on the CPU, and "
            "copying the vector to NumPy, checking and normalizing it."
        ),
    )


def benchmark_detector(
    yolo_world: YoloWorldL, frame: np.ndarray, image_name: str, prompt_embeddings: PromptEmbeddings
) -> model_report.Report:
    model = yolo_world.detector
    image, _ = yolo_world.prepare_image(frame)
    options = benchmark_options(yolo_world.detector_inputs(image, prompt_embeddings))

    return model_report.from_performance(
        model.benchmark(options),
        {"detector": model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, already letterboxed to "
            f"{yolo_world.IMAGE_SIZE}x{yolo_world.IMAGE_SIZE} and scaled to [0, 1], with {len(prompt_embeddings.names)} "
            "encoded COCO prompts; input quantization, detector, YOLOv8 GroupedByRoleProbability box decoder, top "
            f"{yolo_world.top_k} above {yolo_world.score_threshold}, NMS {yolo_world.iou_threshold}. Not timed: CPU image "
            "decoding, both CPU letterboxes and scaling, prompt encoding, unpacking detections, copying them to NumPy, "
            "validating them and mapping them to the frame."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_multi_performance_args(__doc__, argv)
    if args.dataset_id != "coco-2017-val":
        raise SystemExit("expected coco-2017-val")

    mpks = parse_mpks(args.mpk, COMPONENTS)

    names, image_path, frame = load_inputs(args.dataset_dir, ANNOTATIONS, IMAGES, YoloWorldL.PROMPT_SLOTS)
    runtime_dirs = prompt_runtime_dirs(mpks, args.resources)

    with model_package("yolo_world_l", mpks, runtime_dirs) as model_package_dir:
        with YoloWorldL(model_package_dir) as yolo_world:
            # The class's output checks stop the stage before timing if either component fails.
            prompt_embeddings = yolo_world.encode_prompts(names)
            yolo_world.infer(frame, prompt_embeddings)

        # The runners are closed. Core can benchmark each model while the package is still available.
        text_encoder = benchmark_text_encoder(yolo_world)
        detector = benchmark_detector(yolo_world, frame, f"{args.dataset_id} {image_path.name}", prompt_embeddings)

    report = model_report.from_component_performance({"text_encoder": text_encoder, "detector": detector})
    report.save(args.output)


if __name__ == "__main__":
    main()
