"""Measure SigLIP 2 ViT-B/16 zero-shot ImageNet top-1 and top-5 accuracy with its MPKs on a Modalix DevKit.

See docs/getting-started.md for setup and commands. Protocol (Big Vision commit 0127fb6b, get_disclf(224)):
81 canonicalized clip_paper prompt templates per class (first class alias) encoded into normalized class means,
then each ImageNet-2012 val2012 image uses Pillow RGB decode, Big Vision's unantialiased 256x256 bilinear resize,
224x224 center crop, [-1, 1] scaling, and cosine similarity ranking (ties broken by class index). The paper's
exact 78.2% eval config is unpublished.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import numpy as np
from calibration import CLASS_NAMES, VALIDATION_SPLIT, validation_labels
from model_inputs import subset
from model_inputs.package import model_package, runtime_directory
from model_report import log
from model_report.accuracy import (
    RunnerQueue,
    log_progress,
    parse_accuracy_args,
    parse_mpks,
    prefetched,
    save_accuracy_report,
)
from PIL import Image
from utils.accuracy_helpers import canonicalize, decode_rgb, load_verified_npz

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import Siglip2VitB16
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

# fmt: off
# Big Vision commit 0127fb6b337ee2a27bf4e54dea79cff176527356:
# evaluators/proj/image_text/prompt_engineering_constants.py, clip_paper (80 CLIP templates plus the bare class name).
TEMPLATES = (
    "a bad photo of a {}.", "a photo of many {}.", "a sculpture of a {}.",
    "a photo of the hard to see {}.", "a low resolution photo of the {}.", "a rendering of a {}.",
    "graffiti of a {}.", "a bad photo of the {}.", "a cropped photo of the {}.", "a tattoo of a {}.",
    "the embroidered {}.", "a photo of a hard to see {}.", "a bright photo of a {}.",
    "a photo of a clean {}.", "a photo of a dirty {}.", "a dark photo of the {}.", "a drawing of a {}.",
    "a photo of my {}.", "the plastic {}.", "a photo of the cool {}.", "a close-up photo of a {}.",
    "a black and white photo of the {}.", "a painting of the {}.", "a painting of a {}.",
    "a pixelated photo of the {}.", "a sculpture of the {}.", "a bright photo of the {}.",
    "a cropped photo of a {}.", "a plastic {}.", "a photo of the dirty {}.",
    "a jpeg corrupted photo of a {}.", "a blurry photo of the {}.", "a photo of the {}.",
    "a good photo of the {}.", "a rendering of the {}.", "a {} in a video game.", "a photo of one {}.",
    "a doodle of a {}.", "a close-up photo of the {}.", "a photo of a {}.", "the origami {}.",
    "the {} in a video game.", "a sketch of a {}.", "a doodle of the {}.", "a origami {}.",
    "a low resolution photo of a {}.", "the toy {}.", "a rendition of the {}.",
    "a photo of the clean {}.", "a photo of a large {}.", "a rendition of a {}.",
    "a photo of a nice {}.", "a photo of a weird {}.", "a blurry photo of a {}.", "a cartoon {}.",
    "art of a {}.", "a sketch of the {}.", "a embroidered {}.", "a pixelated photo of a {}.",
    "itap of the {}.", "a jpeg corrupted photo of the {}.", "a good photo of a {}.", "a plushie {}.",
    "a photo of the nice {}.", "a photo of the small {}.", "a photo of the weird {}.", "the cartoon {}.",
    "art of the {}.", "a drawing of the {}.", "a photo of the large {}.",
    "a black and white photo of a {}.", "the plushie {}.", "a dark photo of a {}.", "itap of a {}.",
    "graffiti of the {}.", "a toy {}.", "itap of my {}.", "a photo of a cool {}.",
    "a photo of a small {}.", "a tattoo of the {}.", "{}",
)
# fmt: on

COMPONENTS = ("image_encoder", "text_encoder")
# The stage's fingerprint covers this script but not the check file, so the script names the file's SHA-256: a new
# file needs a new value here, which reruns the stage.
TEXT_CHECK = Path(__file__).with_name("text_encoder_check.npz")
TEXT_CHECK_SHA256 = "273bfe20216fb3c1ef681f453335b37b066f687744dec2893154384e3c1305e5"
# BF16 activations keep the text embeddings close to the ONNX's: on every check prompt on a DevKit, the w16a16 build
# scores 0.9999 or more and the w8a16 build, with INT8 weights, 0.995 or more. A missing, corrupt or mismatched text
# encoder falls far below.
MIN_TEXT_COSINE = 0.99
# Images queued on the image encoder at once, so the next input transfers while the MLA runs the current one.
QUEUE_DEPTH = 4


def load_dataset(dataset: Path, limit: int | None) -> tuple[dict[str, int], list[str], int]:
    labels = validation_labels(dataset)
    available = sorted(labels)

    return labels, subset.sample(available, limit), len(available)


def load_text_check(path: Path = TEXT_CHECK, sha256: str = TEXT_CHECK_SHA256) -> dict[str, np.ndarray]:
    return load_verified_npz(
        path,
        sha256,
        error_message=f"{path.name} does not have TEXT_CHECK_SHA256; regenerate it with surgery.py --text-check",
    )


def check_text_encoder(model: Siglip2VitB16, check: dict[str, np.ndarray]) -> list[float]:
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


def encode_classes(model: Siglip2VitB16, class_names: Sequence[str] = CLASS_NAMES) -> np.ndarray:
    classes = []
    started = time.monotonic()

    for index, name in enumerate(class_names, start=1):
        prompt_embeddings = model.encode_text(class_prompts(name))
        classes.append(normalize(np.mean(prompt_embeddings, axis=0)))

        if index == 1 or index % 100 == 0 or index == len(class_names):
            log(f"text encoder: {index}/{len(class_names)} classes, {len(TEMPLATES)} templates/class")

    log(f"Prepared class embeddings in {time.monotonic() - started:.1f} s")

    return np.stack(classes).astype(np.float32)


def class_prompts(name: str) -> list[str]:
    # Big Vision canonicalizes names and templates before formatting, and uses the first class alias.
    name = canonicalize(name, ",").split(",")[0]
    return [canonicalize(template, "{}").format(name) for template in TEMPLATES]


def normalize(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.isfinite(values).all() or not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("invalid embedding: values and norms must be finite and norms positive")

    return values / norms


def predict(
    model: Siglip2VitB16, class_embeddings: np.ndarray, dataset: Path, names: list[str], labels: dict[str, int]
) -> tuple[int, int, float]:
    if not names:
        raise ValueError("no validation images to score")

    def load_inputs(name: str) -> list:
        image = decode_rgb((dataset / name).read_bytes())
        return model.image_inputs(image)

    def collect() -> None:
        nonlocal top1, top5, count
        name, sample = queue.pull()
        embedding = model._normalized(model._output(sample.tensors, "image encoder"), "image encoder")
        # The product Siglip2VitB16.similarity() returns. Its unit-length checks already hold, because normalize() made
        # every class row and _normalized() the image embedding, so the class matrix is not checked per image.
        scores = class_embeddings @ embedding
        ranked = np.argsort(-scores, kind="stable")[:5]

        top1 += int(ranked[0] == labels[name])
        top5 += int(labels[name] in ranked)
        count += 1
        log_progress(count, len(names), started, every=500)

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    top1 = top5 = count = 0
    started = time.monotonic()
    with RunnerQueue(model.image_encoder, options, timeout_ms=model.INFERENCE_TIMEOUT_MS) as queue:
        with closing(prefetched(load_inputs, names)) as images:
            for name, inputs in zip(names, images, strict=True):
                if queue.full:
                    collect()
                queue.push(inputs, name)

        queue.close_input()
        while queue.in_flight:
            collect()

        elapsed = time.monotonic() - started

    return top1, top5, elapsed


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    mpks = parse_mpks(args.mpk, COMPONENTS)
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
    save_accuracy_report(
        args.output,
        args.dataset_id,
        metrics,
        split=VALIDATION_SPLIT,
        evaluated_samples=len(names),
        available_samples=available,
        details={
            "inference_seconds": round(inference_seconds, 1),
            "classes": len(CLASS_NAMES),
            "templates_per_class": len(TEMPLATES),
            "text_reference": "compiled text encoder",
        },
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
