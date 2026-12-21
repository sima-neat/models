"""Calibrate with a deterministic sample from the pinned COCO calibration archive.

Only cal2017 images are eligible, using the same selection seed as YOLOv8n.
Every image receives the complete 80-class COCO prompt bank and an all-active
mask; the image/prompt pairing therefore includes every COCO category.

compile.py encodes COCO_PROMPTS with the quantized text encoder. prompt_batches prepares that encoder's inputs, and
prepare_calibration_data pairs the resulting vectors with the images. compile.py then wraps the arrays for the Model
Compiler. The FP32 baseline and host tests import the preprocessing and tokenizer without it.
"""

import logging
import random
from collections.abc import Iterator, Sequence
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from model_inputs.images import image_names, read_images
from surgery import CALIBRATION_PROMPT_ROWS

IMAGE_SIZE = 640
FILL = 114
CALIBRATION_SEED = 20260930
CALIBRATION_SPLIT = "cal2017"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".webp")
COCO_PROMPTS = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)
LOGGER = logging.getLogger(__name__)
LOGGER.setLevel(logging.INFO)


def prepare_calibration_data(
    dataset: Path, sample_count: int, prompt_vectors: np.ndarray
) -> list[dict[str, np.ndarray]]:
    """Return one detector feed per seeded cal2017 image, each with the vectors of all COCO prompts.

    prompt_vectors holds one unit vector per row, in COCO_PROMPTS order. Images are NHWC, while the ONNX input is NCHW,
    because the Model Compiler takes calibration data channels-last.
    """
    names = calibration_names(dataset, sample_count)
    images = read_images(dataset, names)
    embeddings = prompt_vectors[None]
    mask = np.ones((1, len(prompt_vectors)), np.float32)

    return [
        {"images": preprocess_image(images[name])[None], "text_embeddings": embeddings, "prompt_mask": mask}
        for name in names
    ]


def calibration_names(dataset: Path, count: int) -> list[str]:
    """Return a seeded sample of the dataset's cal2017 images, in sampling order."""
    names = image_names(dataset, IMAGE_SUFFIXES)
    names = [name for name in names if PurePosixPath(name).parent.name == CALIBRATION_SPLIT]
    if count < 1 or len(names) < count:
        raise ValueError(f"cannot select {count} calibration images from {len(names)} {CALIBRATION_SPLIT} images")

    selected = random.Random(CALIBRATION_SEED).sample(names, count)
    LOGGER.info("Calibration images (%d, seed %d): %s", count, CALIBRATION_SEED, selected)

    return selected


def preprocess_image(content):
    """Return the detector input for one encoded image: letterboxed RGB scaled to [0, 1], HWC float32."""
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("cannot decode image")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    _, size, (left, top, right, bottom) = letterbox_geometry(image.shape[1], image.shape[0])
    if size != (image.shape[1], image.shape[0]):
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(FILL, FILL, FILL))

    return image.astype(np.float32) / np.float32(255)


def letterbox_geometry(width, height):
    """Return the letterbox gain, resized (width, height) and (left, top, right, bottom) padding."""
    gain = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    resized = round(width * gain), round(height * gain)

    dx = (IMAGE_SIZE - resized[0]) / 2
    dy = (IMAGE_SIZE - resized[1]) / 2
    left = round(dx - 0.1)
    top = round(dy - 0.1)
    right = round(dx + 0.1)
    bottom = round(dy + 0.1)

    return gain, resized, (left, top, right, bottom)


def prompt_batches(
    prompts: Sequence[str], tokenizer_json: Path, table: np.ndarray
) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
    """Yield the text calibration graph's channels-last inputs in prompt order, with the number of prompts in each.

    The graph encodes CALIBRATION_PROMPT_ROWS independent prompts per run.
    """
    lookup, selectors = tokenize(prompts, tokenizer_json, table)

    for start in range(0, len(prompts), CALIBRATION_PROMPT_ROWS):
        count = min(CALIBRATION_PROMPT_ROWS, len(prompts) - start)
        # Repeat the last prompt to retain one static shape, including the final partial group.
        indices = np.minimum(np.arange(start, start + CALIBRATION_PROMPT_ROWS), len(prompts) - 1)
        yield (
            count,
            {
                "token_embeddings": np.ascontiguousarray(lookup[indices].transpose(1, 0, 2, 3)),
                "eos_selector": np.ascontiguousarray(selectors[indices].transpose(1, 0, 2, 3)),
            },
        )


def tokenize(prompts, tokenizer_json, table):
    """Return each prompt's token vectors [N, 1, 77, 512] and its one-hot end-of-text selector [N, 1, 96, 1]."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    tokenizer.no_truncation()
    tokenizer.enable_padding(length=77, pad_id=49407, pad_token="<|endoftext|>")

    ids = [encoding.ids for encoding in tokenizer.encode_batch(prompts)]
    if any(len(row) != 77 for row in ids):
        raise ValueError("a prompt exceeds CLIP's 77-token context")

    ids = np.asarray(ids, np.int64)
    selectors = np.zeros((len(ids), 1, 96, 1), np.float32)
    selectors[np.arange(len(ids)), 0, ids.argmax(axis=1), 0] = 1

    return table[ids][:, None, :, :].astype(np.float32), selectors


def normalize_prompts(vectors: np.ndarray) -> np.ndarray:
    """Return the BF16 vectors at unit length, rejecting any the encoder left further than 2% from it."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(abs(norms - 1) > 0.02):
        raise ValueError("invalid BF16 calibration prompt embeddings")

    # Preserve the original per-prompt FP32 normalization order.
    return np.stack([vector / np.linalg.norm(vector) for vector in vectors])
