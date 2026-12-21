r"""Measure SigLIP 2 ViT-B/16's zero-shot ImageNet top-1 and top-5 from Siglip2VitB16's public predictions.

Run from /media/nvme/neat-tests/siglip2_vit_b_16 on a DevKit set up as in step 8 of docs/getting-started.md.

    build=build/siglip2_vit_b_16/w8a16
    ~/pyneat/bin/python models/siglip2_vit_b_16/scripts/accuracy.py \
        --mpk image_encoder=$build/image_encoder/siglip2_vit_b_16_w8a16_image_encoder_mpk.tar.gz \
        --mpk text_encoder=$build/text_encoder/siglip2_vit_b_16_w8a16_text_encoder_mpk.tar.gz \
        --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
        --output results/accuracy

It writes results/accuracy/model-report.json. Add --limit 100 for a quick trial on a seeded subset.

At startup, the text encoder encodes 81 canonicalized prompt templates for each of the 1,000 classes. Each class
embedding is the normalized mean of its normalized prompt embeddings. Each validation image then gets the prediction
infer() gives: Pillow decoding, Big Vision's bilinear 256x256 resize, center crop, values from -1 to 1, the image
encoder and cosine similarity to every class embedding. Top-1 and top-5 count the label among the highest-similarity
classes, ties broken by class index.

Recipe: Big Vision commit 0127fb6b337ee2a27bf4e54dea79cff176527356, configs/proj/image_text/common.py get_disclf(224)
and evaluators/proj/image_text/discriminative_classifier.py defaults: canonicalized clip_paper templates, first class
alias, normalized prompt ensemble and cosine ranking. The release does not publish the exact evaluation config for its
paper score; reproducing 78.2% is unverified.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import string
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import model_report
import numpy as np
from calibration import CLASS_NAMES, VALIDATION_SPLIT, validation_labels
from model_inputs import subset
from model_inputs.package import model_package, runtime_directory
from model_report import log
from PIL import Image

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import Siglip2VitB16
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

# Big Vision commit 0127fb6b337ee2a27bf4e54dea79cff176527356:
# evaluators/proj/image_text/prompt_engineering_constants.py, clip_paper (80 CLIP templates plus the bare class name).
TEMPLATES = (
    "a bad photo of a {}.",
    "a photo of many {}.",
    "a sculpture of a {}.",
    "a photo of the hard to see {}.",
    "a low resolution photo of the {}.",
    "a rendering of a {}.",
    "graffiti of a {}.",
    "a bad photo of the {}.",
    "a cropped photo of the {}.",
    "a tattoo of a {}.",
    "the embroidered {}.",
    "a photo of a hard to see {}.",
    "a bright photo of a {}.",
    "a photo of a clean {}.",
    "a photo of a dirty {}.",
    "a dark photo of the {}.",
    "a drawing of a {}.",
    "a photo of my {}.",
    "the plastic {}.",
    "a photo of the cool {}.",
    "a close-up photo of a {}.",
    "a black and white photo of the {}.",
    "a painting of the {}.",
    "a painting of a {}.",
    "a pixelated photo of the {}.",
    "a sculpture of the {}.",
    "a bright photo of the {}.",
    "a cropped photo of a {}.",
    "a plastic {}.",
    "a photo of the dirty {}.",
    "a jpeg corrupted photo of a {}.",
    "a blurry photo of the {}.",
    "a photo of the {}.",
    "a good photo of the {}.",
    "a rendering of the {}.",
    "a {} in a video game.",
    "a photo of one {}.",
    "a doodle of a {}.",
    "a close-up photo of the {}.",
    "a photo of a {}.",
    "the origami {}.",
    "the {} in a video game.",
    "a sketch of a {}.",
    "a doodle of the {}.",
    "a origami {}.",
    "a low resolution photo of a {}.",
    "the toy {}.",
    "a rendition of the {}.",
    "a photo of the clean {}.",
    "a photo of a large {}.",
    "a rendition of a {}.",
    "a photo of a nice {}.",
    "a photo of a weird {}.",
    "a blurry photo of a {}.",
    "a cartoon {}.",
    "art of a {}.",
    "a sketch of the {}.",
    "a embroidered {}.",
    "a pixelated photo of a {}.",
    "itap of the {}.",
    "a jpeg corrupted photo of the {}.",
    "a good photo of a {}.",
    "a plushie {}.",
    "a photo of the nice {}.",
    "a photo of the small {}.",
    "a photo of the weird {}.",
    "the cartoon {}.",
    "art of the {}.",
    "a drawing of the {}.",
    "a photo of the large {}.",
    "a black and white photo of a {}.",
    "the plushie {}.",
    "a dark photo of a {}.",
    "itap of a {}.",
    "graffiti of the {}.",
    "a toy {}.",
    "itap of my {}.",
    "a photo of a cool {}.",
    "a photo of a small {}.",
    "a tattoo of the {}.",
    "{}",
)

COMPONENTS = ("image_encoder", "text_encoder")
# The stage's fingerprint covers this script but not the check file, so the script names the file's SHA-256: a new
# file needs a new value here, which reruns the stage.
TEXT_CHECK = Path(__file__).with_name("text_encoder_check.npz")
TEXT_CHECK_SHA256 = "273bfe20216fb3c1ef681f453335b37b066f687744dec2893154384e3c1305e5"
# BF16 activations keep the text embeddings close to the ONNX's: on every check prompt on a DevKit, the w16a16 build
# scores 0.9999 or more and the w8a16 build, with INT8 weights, 0.995 or more. A missing, corrupt or mismatched text
# encoder falls far below.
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


def load_text_check(path: Path = TEXT_CHECK, sha256: str = TEXT_CHECK_SHA256) -> dict[str, np.ndarray]:
    """The check's arrays, from a file with the SHA-256 the script names."""
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError(f"{path.name} does not have TEXT_CHECK_SHA256; regenerate it with surgery.py --text-check")

    with np.load(io.BytesIO(content), allow_pickle=False) as arrays:
        return {name: arrays[name] for name in arrays.files}


def check_text_encoder(model: Siglip2VitB16, check: dict[str, np.ndarray]) -> list[float]:
    """Embed each check prompt; fail unless every embedding is within MIN_TEXT_COSINE of the FP32 ONNX's."""
    prompts = check["prompts"].tolist()
    embeddings = model.encode_text(prompts)
    expected = normalize(check["text_embeds"])

    cosines = np.sum(embeddings * expected, axis=1).tolist()
    for prompt, cosine in zip(prompts, cosines, strict=True):
        log(f"text encoder: {prompt!r} has cosine similarity {cosine:.5f} with the FP32 ONNX")

    # A NaN fails as well.
    if not all(cosine >= MIN_TEXT_COSINE for cosine in cosines):
        found = ", ".join(f"{cosine:.5f}" for cosine in cosines)
        raise ValueError(
            f"the text encoder strays from the FP32 ONNX: cosine similarities {found}, "
            f"each must be at least {MIN_TEXT_COSINE}"
        )

    return cosines


def normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.isfinite(values).all() or not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("invalid embedding: values and norms must be finite and norms positive")

    return values / norms


def class_prompts(name: str) -> list[str]:
    # Big Vision canonicalizes names and templates before formatting, and uses the first class alias.
    def canonicalize(text, keep):
        punctuation = str.maketrans("", "", string.punctuation)
        text = keep.join(part.translate(punctuation) for part in text.replace("_", " ").split(keep))
        return re.sub(r"\s+", " ", text.lower()).strip()

    name = canonicalize(name, ",").split(",")[0]
    return [canonicalize(template, "{}").format(name) for template in TEMPLATES]


def encode_classes(model: Siglip2VitB16, class_names: Sequence[str] = CLASS_NAMES) -> np.ndarray:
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
    model: Siglip2VitB16, class_embeddings: np.ndarray, dataset: Path, names: list[str], labels: dict[str, int]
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
        # The product Siglip2VitB16.similarity() returns. Its unit-length checks already hold, because normalize() made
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
        model_package("siglip2_vit_b_16", mpks, {"text_encoder": text_assets}) as model_package_dir,
        Siglip2VitB16(model_package_dir) as model,
    ):
        check_text_encoder(model, load_text_check())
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
