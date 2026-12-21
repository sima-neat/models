r"""Benchmark YOLO-World L's BF16 text encoder and its detector separately with Neat and save one report.

An application encodes its prompts once, so the two get separate measurements. The text encoder runs one tokenized
prompt. The detector runs a COCO image with the 80 COCO names already encoded, through Neat's YOLOv8 box decoder.
Neat's image preprocessing takes only models with one input, and the detector also takes the prompt vectors and mask,
so its image is letterboxed and scaled on the CPU before the timing.

Set up the DevKit shell as in step 7 of docs/getting-started.md, with requirements-performance.txt installed.
Run from /media/nvme/neat-tests/yolo_world_l.

    build=build/yolo_world_l/w16a16_w8a8_mixed
    ~/pyneat/bin/python models/yolo_world_l/scripts/performance.py \
        --mpk text_encoder=$build/text_encoder/yolo_world_l_w16a16_w8a8_mixed_text_encoder_mpk.tar.gz \
        --mpk detector=$build/detector/yolo_world_l_w16a16_w8a8_mixed_detector_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/performance

It writes results/performance/model-report.json, with each component's measurement, text_encoder-benchmark-report.json
and detector-benchmark-report.json, beside it.
"""

# Copied from models/yolo_world_s/scripts/performance.py

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import PromptEmbeddings, YoloWorldL
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args, parse_mpks, prompt_runtime_dirs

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
    args = parse_args(argv, __doc__)
    mpks = parse_mpks(args.mpk)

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
