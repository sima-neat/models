"""Score EfficientSAM3 RepViT-M's converted FP32 text encoder and image model on COCO val2017 boxes and masks.

See docs/local-accuracy-development.md for host baseline setup and commands.

Shared with accuracy.py: image selection, prompts, image reader, best-query merge, COCO results and scorer, and
Efficientsam3RepvitM's tokenizer, image preparation and box and mask restoring. ONNX Runtime runs both graphs in FP32.
Without CUDA, several processes share the images, because one image takes 80 runs. COCO scores them together.
"""

from __future__ import annotations

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from inference import Efficientsam3RepvitM, PromptEmbedding
from model_report import onnx_baseline
from model_report.accuracy import log_progress
from surgery import GRAPHS, GRID, IMAGE_SIZE, TOKENIZER_FILE, UPSTREAM_GRID
from utils.accuracy_helpers import BestQueries, coco_detections, read_rgb

CONDITIONS = (
    f"all {accuracy.COCO_CLASS_COUNT} COCO prompts, {IMAGE_SIZE}x{IMAGE_SIZE} bilinear stretch, top "
    f"{accuracy.MAX_DETECTIONS[-1]} name and query pairs per image; SAM 3's text encoder in place of the fine-tuned "
    f"release's MobileCLIP-S0, and a {GRID}x{GRID} image grid in place of its {UPSTREAM_GRID}x{UPSTREAM_GRID}"
)
# Eight processes of one thread finish more runs than four of two or one with every thread. The outputs do not depend on
# the thread count.
CPU_PROCESSES = 8
CPU_THREADS = 1


class OnnxEfficientsam3RepvitM(Efficientsam3RepvitM):
    """inference.py's class with the converted FP32 graphs on the host in place of the MPKs."""

    def __init__(
        self, model_dir: Path, image_model: ort.InferenceSession, text_encoder: ort.InferenceSession | None = None
    ) -> None:
        self._tokenizer = self._load_tokenizer(model_dir / TOKENIZER_FILE)
        self.image_model = image_model
        self.text_encoder = text_encoder

    def encode_prompt(self, prompt: str) -> PromptEmbedding:
        tokens = self.tokenize(prompt)
        (features,) = self.text_encoder.run(["text_features"], {"token_one_hot": self.one_hot(tokens)})

        return PromptEmbedding(prompt, self.pack(features, tokens))

    def predict(self, pixels: np.ndarray, prompt_embedding: PromptEmbedding) -> tuple[np.ndarray, np.ndarray]:
        """Return detections [200, 6] and mask logits [200, 192, 192], as read_outputs() returns the MPK's."""
        feeds = {"pixel_values": pixels.transpose(2, 0, 1)[None], "text": prompt_embedding.text}
        detections, mask_logits = self.image_model.run(["detections", "mask_logits"], feeds)

        return detections[0], mask_logits[0]


def predict(
    model: OnnxEfficientsam3RepvitM, args: argparse.Namespace, names: list[str], categories: list[int], records: list
) -> list[dict]:
    """Return COCO results in dataset order, from this process on CUDA and from CPU_PROCESSES processes otherwise."""
    prompts = list(zip(categories, [model.encode_prompt(name) for name in names], strict=True))
    image_dir = args.dataset_dir / accuracy.IMAGES
    started = time.monotonic()
    detections: list[dict] = []

    if len(records) == 1 or model.image_model.get_providers()[0] != "CPUExecutionProvider":
        for count, record in enumerate(records, start=1):
            detections.extend(detect(model, prompts, image_dir, record))
            log_progress(count, len(records), started, every=10)
        return detections

    with ProcessPoolExecutor(
        CPU_PROCESSES, multiprocessing.get_context("spawn"), start_worker, (args.model_dir, prompts, image_dir)
    ) as workers:
        for count, results in enumerate(workers.map(detect_in_worker, records), start=1):
            detections.extend(results)
            log_progress(count, len(records), started, every=10)

    return detections


def detect(
    model: OnnxEfficientsam3RepvitM, prompts: list[tuple[int, PromptEmbedding]], image_dir: Path, record: dict
) -> list[dict]:
    """Return one image's COCO results over every category's prompt."""
    pixels = model.prepare_image(read_rgb(image_dir / record["file_name"], record))
    best = BestQueries(accuracy.MAX_DETECTIONS[-1])
    for category, prompt_embedding in prompts:
        best.add(category, *model.predict(pixels, prompt_embedding))

    instances = model.restore(*best.selected(), record["width"], record["height"])

    return coco_detections(instances, best.categories, record["id"])


def start_worker(model_dir: Path, prompts: list[tuple[int, PromptEmbedding]], image_dir: Path) -> None:
    global detect_record
    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    graph = str(model_dir / GRAPHS["image_model"])
    session = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])
    detect_record = partial(detect, OnnxEfficientsam3RepvitM(model_dir, session), prompts, image_dir)


def detect_in_worker(record: dict) -> list[dict]:
    return detect_record(record)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available, names, categories = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    text_graph = args.model_dir / GRAPHS["text_encoder"]
    image_graph = args.model_dir / GRAPHS["image_model"]
    text_encoder = onnx_baseline.open_session(text_graph)
    image_model = onnx_baseline.open_session(image_graph)
    model = OnnxEfficientsam3RepvitM(args.model_dir, image_model, text_encoder)

    detections = predict(model, args, names, categories, records)
    if args.validate_only:
        return 0

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    graphs = {text_graph: text_encoder, image_graph: image_model}
    onnx_baseline.save(args, graphs, image_ids, available, metrics, CONDITIONS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
