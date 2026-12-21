r"""Measure YOLO-World L's BF16 text encoder and its image detection separately with Neat.

An application encodes its prompts once, so the two get separate reports. One text sample is one prompt, tokenized and
looked up on the CPU, through the text encoder to its normalized vector. One detector sample is one infer() call: a COCO
image in a 720p RGB frame, letterboxed and scaled on the CPU, through the detector and Neat's box decoder, to boxes in
frame pixels. The 80 COCO names are encoded before the detector's timing. Neat's image preprocessing takes only models
with one input, and the detector also takes the prompt vectors and mask.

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

import argparse
import json
import random
from pathlib import Path

import model_report
import numpy as np
from inference import PromptEmbeddings, YoloWorldL
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package, runtime_directory
from model_report.pipeline import benchmark_pipeline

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
    """The 80 COCO names in category-ID order, and one val2017 image, chosen with a fixed seed, in a 720p frame."""
    annotations = json.loads((dataset / ANNOTATIONS).read_text())
    categories = sorted(annotations["categories"], key=lambda item: item["id"])
    if len(categories) != YoloWorldL.PROMPT_SLOTS:
        raise SystemExit(f"expected {YoloWorldL.PROMPT_SLOTS} COCO categories, found {len(categories)}")

    record = random.Random(0).choice(sorted(annotations["images"], key=lambda item: item["id"]))
    image_path = dataset / IMAGES / record["file_name"]
    names = [item["name"] for item in categories]
    frame = letterbox_to_720p(read_rgb(image_path))

    return names, image_path, frame


def benchmark_text_encoder(model: YoloWorldL) -> model_report.Report:
    """Time one prompt from its text to its normalized vector."""
    inputs = model.text_inputs(TEXT_PROMPT)
    # encode_prompts() builds a runner on every call. One open runner keeps that setup out of each sample.
    runner = model.text_encoder.build(inputs)

    def encode_prompt() -> np.ndarray:
        tensors = model.text_inputs(TEXT_PROMPT)
        outputs = runner.run(tensors, timeout_ms=model.INFERENCE_TIMEOUT_MS)

        return model._unit_vector(outputs, TEXT_PROMPT)

    return benchmark_pipeline(
        encode_prompt,
        model.text_encoder,
        component="text_encoder",
        close=runner.close,
        workload=(
            f"one prompt ({TEXT_PROMPT!r}) padded to {model.CONTEXT_TOKENS} tokens; tokenization and token lookup on "
            f"the CPU, BF16 text encoder, and its {model.EMBEDDING_SIZE}-value vector checked and normalized on the CPU. "
            "Not timed: loading the tokenizer and token table, and building the runner."
        ),
        inputs=inputs,
    )


def benchmark_detector(
    model: YoloWorldL, frame: np.ndarray, image_name: str, prompt_embeddings: PromptEmbeddings
) -> model_report.Report:
    """Time infer() from the frame to its boxes, with the prompts already encoded."""
    image, _ = model.prepare_image(frame)
    workload = (
        f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, letterboxed to "
        f"{model.IMAGE_SIZE}x{model.IMAGE_SIZE} and scaled to [0, 1] on the CPU, with "
        f"{len(prompt_embeddings.names)} prepared COCO prompts; input quantization, detector, YOLOv8 "
        f"GroupedByRoleProbability BoxDecode, top {model.top_k} above {model.score_threshold}, NMS "
        f"{model.iou_threshold}, and boxes mapped to the frame on the CPU. "
        "Not timed: CPU image decoding, 720p letterboxing and prompt encoding."
    )

    return benchmark_pipeline(
        lambda: model.infer(frame, prompt_embeddings),
        model.detector,
        component="detector",
        close=model.close,
        workload=workload,
        inputs=model.detector_inputs(image, prompt_embeddings),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    mpks = parse_mpks(args.mpk)

    names, image_path, frame = load_inputs(args.dataset_dir)

    runtime_dirs = {
        "prompt_assets": runtime_directory(
            mpks["text_encoder"],
            args.resources,
            component="text_encoder",
            folder="prompt_assets",
            marker="tokenizer.json",
        )
    }

    with (
        model_package("yolo_world_l", mpks, runtime_dirs) as model_package_dir,
        YoloWorldL(model_package_dir) as model,
    ):
        prompt_embeddings = model.encode_prompts(names)
        # The class's output checks stop the stage before timing if the prediction fails.
        model.infer(frame, prompt_embeddings)

        # The detector's benchmark closes its runner, so the text encoder then has the MLA to itself.
        detector = benchmark_detector(model, frame, f"{args.dataset_id} {image_path.name}", prompt_embeddings)
        text_encoder = benchmark_text_encoder(model)

    report = model_report.from_component_performance({"text_encoder": text_encoder, "detector": detector})
    report.save(args.output)


if __name__ == "__main__":
    main()
