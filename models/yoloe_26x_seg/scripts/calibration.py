"""Provide compile.py with YOLOE-26's COCO calibration images, each paired with a seeded set of COCO prompts."""

import logging
import random
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from model_inputs.images import image_names, read_images
from surgery import CONTEXT_TOKENS, DETECTOR_INPUTS, IMAGE_SIZE, PROMPT_SLOTS

FILL = 114
CALIBRATION_SEED = 20261223
CALIBRATION_SPLIT = "cal2017"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".webp")
# CLIP's padding after the end-of-text token, as Ultralytics' tokenizer pads: token 0, "!".
PAD_TOKEN = 0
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
    """Return one detector feed per seeded cal2017 image, each with a seeded set of 1 to 80 COCO prompts.

    prompt_vectors holds the BF16 text encoder's class embedding of each COCO prompt, in COCO_PROMPTS order. Each image
    gets its own prompt count and prompts in the first slots, as an application fills them, and the prompt mask marks
    those slots, so calibration sees full and sparse vocabularies. Images are NHWC, while the ONNX input is NCHW,
    because the Model Compiler takes calibration data channels-last.
    """
    if prompt_vectors.shape != (len(COCO_PROMPTS), DETECTOR_INPUTS["text_embeddings"][-1]):
        raise ValueError(f"expected one prompt vector per COCO prompt, got {prompt_vectors.shape}")

    names = calibration_names(dataset, sample_count)
    images = read_images(dataset, names)
    rng = random.Random(CALIBRATION_SEED)

    feeds = []
    for name in names:
        prompts = rng.sample(range(len(COCO_PROMPTS)), rng.randint(1, PROMPT_SLOTS))
        embeddings = np.zeros(DETECTOR_INPUTS["text_embeddings"], np.float32)
        embeddings[0, : len(prompts)] = prompt_vectors[prompts]
        mask = np.zeros(DETECTOR_INPUTS["prompt_mask"], np.float32)
        mask[0, : len(prompts)] = 1
        feeds.append(
            {"images": preprocess_image(images[name])[None], "text_embeddings": embeddings, "prompt_mask": mask}
        )

    return feeds


def calibration_names(dataset: Path, count: int) -> list[str]:
    """Return a seeded sample of the dataset's cal2017 images, in sampling order."""
    names = image_names(dataset, IMAGE_SUFFIXES)
    names = [name for name in names if PurePosixPath(name).parent.name == CALIBRATION_SPLIT]
    if count < 1 or len(names) < count:
        raise ValueError(f"cannot select {count} calibration images from {len(names)} {CALIBRATION_SPLIT} images")

    selected = random.Random(CALIBRATION_SEED).sample(names, count)
    LOGGER.info("Calibration images (%d, seed %d): %s", count, CALIBRATION_SEED, selected)

    return selected


def preprocess_image(content: bytes) -> np.ndarray:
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


def letterbox_geometry(width: int, height: int) -> tuple[float, tuple[int, int], tuple[int, int, int, int]]:
    """Return Ultralytics' letterbox gain, resized (width, height) and (left, top, right, bottom) padding."""
    gain = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    resized = round(width * gain), round(height * gain)

    dx = (IMAGE_SIZE - resized[0]) / 2
    dy = (IMAGE_SIZE - resized[1]) / 2
    left = round(dx - 0.1)
    top = round(dy - 0.1)
    right = round(dx + 0.1)
    bottom = round(dy + 0.1)

    return gain, resized, (left, top, right, bottom)


def tokenize(prompts: Sequence[str], tokenizer_json: Path) -> np.ndarray:
    """Return each prompt's CLIP token IDs [N, 77], padded with zeros after the end-of-text token."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_json))
    tokenizer.no_truncation()
    tokenizer.enable_padding(length=CONTEXT_TOKENS, pad_id=PAD_TOKEN, pad_token="!")

    ids = [encoding.ids for encoding in tokenizer.encode_batch(list(prompts))]
    if any(len(row) != CONTEXT_TOKENS for row in ids):
        raise ValueError(f"a prompt exceeds the {CONTEXT_TOKENS}-token context")

    return np.asarray(ids, np.int64)


def normalize_prompts(vectors: np.ndarray) -> np.ndarray:
    """Return the BF16 vectors at unit length, rejecting any the encoder left further than 2% from it."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(abs(norms - 1) > 0.02):
        raise ValueError("invalid BF16 calibration prompt embeddings")

    return (vectors / norms).astype(np.float32)
