r"""Measure CLIP ViT-B/16's zero-shot ImageNet top-1 and top-5 from ClipVitB16's public predictions.

Run from /media/nvme/neat-tests/clip_vit_b_16 on a DevKit set up as in step 8 of docs/getting-started.md.

    ~/pyneat/bin/python models/clip_vit_b_16/scripts/accuracy.py \
        --mpk image_encoder=build/clip_vit_b_16/w8a16/image_encoder/clip_vit_b_16_w8a16_image_encoder_mpk.tar.gz \
        --mpk text_encoder=build/clip_vit_b_16/w8a16/text_encoder/clip_vit_b_16_w8a16_text_encoder_mpk.tar.gz \
        --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
        --output results/accuracy

It writes results/accuracy/model-report.json. Add --limit 100 for a quick trial on a seeded subset.

Protocol, from OpenAI CLIP's notebooks/Prompt_Engineering_for_ImageNet.ipynb (commit d05afc4): every ImageNet 2012
validation image or a seeded sample of them, scored against all 1,000 classes. At startup, the text encoder encodes the
notebook's 80 prompt templates for each class, and each class embedding is the normalized mean of its normalized prompt
embeddings. Each image gets the prediction infer() gives: Pillow decoding, bicubic resize of the shorter side to 224,
center crop, CLIP normalization, the image encoder and cosine similarity to every class embedding. Top-1 and top-5 count
the label among the highest-similarity classes, ties broken by class index.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import model_report
import numpy as np
from calibration import CLASS_NAMES, TEMPLATES, VALIDATION_SPLIT, validation_labels
from model_inputs import subset
from model_inputs.package import model_package, runtime_directory
from model_report import log
from PIL import Image

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import ClipVitB16
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

COMPONENTS = ("image_encoder", "text_encoder")
# The accuracy fingerprint hashes this script but not the file beside it, so the script pins the file's checksum.
TEXT_PROBE = Path(__file__).with_name("text_probe.npz")
TEXT_PROBE_SHA256 = "0c2b26bbee9ee7587a0b39df3e2e354eef3b2a434c6f7d97bad7398a36df5aac"
# BF16 activations keep the text encoder's end-of-text rows close to FP32: on every probe prompt on a DevKit, the
# w16a16 build scores 0.9998 or more and the w8a16 build, with INT8 weights, 0.9975 or more. A broken text encoder
# scores far lower. Token rows shifted by one score 0.27 to 0.56.
MIN_TEXT_COSINE = 0.99
# Images decode, resize and crop on worker threads while the MPK runs. Pillow and NumPy release the GIL.
WORKERS = 4
PREFETCH = 8
# Images queued on the image encoder at once, so the next input transfers while the MLA runs the current one.
QUEUE_DEPTH = 4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=<path>, for each component")
    parser.add_argument("--dataset", required=True, help="imagenet-2012-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument(
        "--resources", type=Path, help="package root; text_encoder/tokenizer.json defaults to the MPK location"
    )
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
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


def load_dataset(dataset: Path, limit: int | None) -> tuple[dict[str, int], list[str], int]:
    """Each validation image's class index, the seeded sample of image names, and the population size."""
    labels = validation_labels(dataset)
    available = sorted(labels)

    return labels, subset.sample(available, limit), len(available)


def load_text_probe(path: Path = TEXT_PROBE) -> dict[str, np.ndarray]:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != TEXT_PROBE_SHA256:
        raise ValueError(f"{path} does not match TEXT_PROBE_SHA256")

    with np.load(io.BytesIO(content)) as saved:
        return {name: saved[name] for name in saved.files}


def check_text_encoder(model: ClipVitB16, probe: dict[str, np.ndarray]) -> None:
    """Encode each probe prompt; stop unless every embedding is within MIN_TEXT_COSINE of its FP32 end-of-text row."""
    prompts = probe["prompts"].tolist()
    embeddings = model.encode_text(prompts)
    expected = normalize(probe["text_embeds"])

    cosines = np.sum(embeddings * expected, axis=1)
    for prompt, cosine in zip(prompts, cosines, strict=True):
        log(f"text encoder, {prompt!r}: cosine similarity {cosine:.5f} with FP32")

    # A NaN fails the comparison too.
    low = [f"{prompt!r} ({cosine:.4f})" for prompt, cosine in zip(prompts, cosines) if not cosine >= MIN_TEXT_COSINE]
    if low:
        raise ValueError(f"text encoder end-of-text rows below cosine {MIN_TEXT_COSINE} with FP32: {', '.join(low)}")


def normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.isfinite(values).all() or not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("invalid embedding: values and norms must be finite and norms positive")

    return values / norms


def class_prompts(name: str) -> list[str]:
    return [template.format(name) for template in TEMPLATES]


def encode_classes(model: ClipVitB16, class_names: Sequence[str] = CLASS_NAMES) -> np.ndarray:
    """One unit-length embedding per class: the normalized mean of its normalized prompt embeddings."""
    classes = []
    started = time.monotonic()

    for index, name in enumerate(class_names, start=1):
        prompt_embeddings = model.encode_text(class_prompts(name))
        classes.append(normalize(np.mean(prompt_embeddings, axis=0)))

        if index == 1 or index % 100 == 0 or index == len(class_names):
            log(f"text encoder: {index}/{len(class_names)} classes, {len(TEMPLATES)} templates/class")

    log(f"Prepared class embeddings in {time.monotonic() - started:.1f} s")

    return np.stack(classes).astype(np.float32)


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))

        while pending:
            yield pending.popleft().result()


def decode_rgb(content: bytes) -> np.ndarray:
    """The image as HWC uint8 RGB, decoded with Pillow without applying its EXIF orientation."""
    with Image.open(io.BytesIO(content)) as source:
        return np.asarray(source.convert("RGB"))


def predict(
    model: ClipVitB16, class_embeddings: np.ndarray, dataset: Path, names: list[str], labels: dict[str, int]
) -> tuple[int, int, float]:
    """Count top-1 and top-5 hits in dataset order and time the loop, including image loading.

    Images queue on the class's configured image encoder, at most QUEUE_DEPTH at a time. A single-component runner
    returns outputs in push order, so each output belongs to the oldest image still pending.
    """
    if not names:
        raise ValueError("no validation images to score")

    def load_inputs(name: str) -> list:
        image = decode_rgb((dataset / name).read_bytes())
        return model.image_inputs(image)

    def collect_oldest() -> None:
        """Pull the oldest pending image's output, count its hits and report progress."""
        nonlocal top1, top5, count
        name, _ = pending[0]
        sample = runner.pull(model.INFERENCE_TIMEOUT_MS)
        if sample is None or not sample.tensors:
            raise RuntimeError(
                f"the image encoder returned no output for {name} within {model.INFERENCE_TIMEOUT_MS} ms"
            )

        embedding = model._normalized(model._output(sample.tensors, "image encoder"), "image encoder")
        # The product ClipVitB16.similarity() returns. Its unit-length checks already hold, because normalize() made
        # every class row and _normalized() the image embedding, so the class matrix is not checked per image.
        scores = class_embeddings @ embedding
        ranked = np.argsort(-scores, kind="stable")[:5]
        top1 += int(ranked[0] == labels[name])
        top5 += int(labels[name] in ranked)
        pending.popleft()

        count += 1
        if count == 1 or count % 500 == 0 or count == len(names):
            log(f"{count}/{len(names)} images, {(time.monotonic() - started) / count * 1000:.0f} ms/image")

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    top1 = top5 = count = 0
    # Pushed images with their input tensors, which stay alive until the image's output is pulled.
    pending: deque[tuple[str, list]] = deque()
    runner = None

    started = time.monotonic()
    try:
        with closing(prefetched(load_inputs, names)) as inputs:
            for name, tensors in zip(names, inputs, strict=True):
                if runner is None:
                    runner = model.image_encoder.build(tensors, run_options=options)

                if len(pending) == QUEUE_DEPTH:
                    collect_oldest()

                if not runner.push(tensors):
                    raise RuntimeError(f"the image encoder rejected {name}")
                pending.append((name, tensors))

        runner.close_input()
        while pending:
            collect_oldest()

        elapsed = time.monotonic() - started
    finally:
        if runner is not None:
            runner.close()

    return top1, top5, elapsed


def save_report(args: argparse.Namespace, metrics: dict[str, float], evaluated: int, available: int, details: dict):
    """Save model-report.json and print the rounded metrics as the last line on stdout."""
    report = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": metrics,
                "split": VALIDATION_SPLIT,
                "evaluated_samples": evaluated,
                "available_samples": available,
                "details": details,
            },
        }
    )
    report.save(args.output)

    measured = report.document["datasets"][args.dataset_id]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpks = parse_mpks(args.mpk)
    labels, names, available = load_dataset(args.dataset_dir, args.limit)

    log(f"Pillow {Image.__version__}, NumPy {np.__version__}")
    text_assets = runtime_directory(
        mpks["text_encoder"], args.resources, component="text_encoder", folder="text_encoder", marker="tokenizer.json"
    )

    with (
        model_package("clip_vit_b_16", mpks, {"text_encoder": text_assets}) as model_package_dir,
        ClipVitB16(model_package_dir) as model,
    ):
        check_text_encoder(model, load_text_probe())
        class_embeddings = encode_classes(model)
        top1, top5, inference_seconds = predict(model, class_embeddings, args.dataset_dir, names, labels)

    metrics = {"top1_accuracy": top1 / len(names), "top5_accuracy": top5 / len(names)}
    details = {
        "inference_seconds": round(inference_seconds, 1),
        "classes": len(CLASS_NAMES),
        "templates_per_class": len(TEMPLATES),
        "text_reference": "compiled text encoder",
    }
    save_report(args, metrics, len(names), available, details)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
