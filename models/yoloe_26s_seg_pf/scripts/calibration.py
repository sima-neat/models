"""Provide compile.py with YOLOE-26-seg-pf's COCO calibration and fidelity images, letterboxed as Ultralytics' predict
letterboxes them.

Copied from models/yoloe_26s_seg/scripts/calibration.py, without the prompts, which this model does not take, and with
the fidelity selection model.yaml declares.
"""

import logging
import random
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from model_inputs.images import image_names, read_images
from model_registry.model import load_model
from surgery import IMAGE_SIZE

MODEL_DIR = Path(__file__).resolve().parents[1]
FILL = 114
CALIBRATION_SEED = 20261223
CALIBRATION_SPLIT = "cal2017"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".webp")
LOGGER = logging.getLogger(__name__)
LOGGER.setLevel(logging.INFO)


def prepare_calibration_data(dataset: Path, sample_count: int) -> list[dict[str, np.ndarray]]:
    """Return one feed per seeded cal2017 image, in sampling order. Images are NHWC, while the ONNX input is NCHW,
    because the Model Compiler takes calibration data channels-last."""
    names = calibration_names(dataset, sample_count)
    images = read_images(dataset, names)

    return [{"images": preprocess_image(images[name])[None]} for name in names]


def calibration_names(dataset: Path, count: int) -> list[str]:
    """Return a seeded sample of the dataset's cal2017 images, in sampling order."""
    names = split_names(dataset)
    if count < 1 or len(names) < count:
        raise ValueError(f"cannot select {count} calibration images from {len(names)} {CALIBRATION_SPLIT} images")

    selected = random.Random(CALIBRATION_SEED).sample(names, count)
    LOGGER.info("Calibration images (%d, seed %d): %s", count, CALIBRATION_SEED, selected)

    return selected


def fidelity_samples(dataset: Path) -> list[np.ndarray]:
    """Return the HWC images model.yaml's numerical_fidelity selects: the cal2017 images shuffled with its seed, from
    its offset."""
    selection = load_model(MODEL_DIR)["numerical_fidelity"]["selection"]
    seed, offset, samples = (int(selection[key]) for key in ("seed", "offset", "samples"))
    names = split_names(dataset)
    if offset + samples > len(names):
        raise ValueError(f"the fidelity selection needs {offset + samples} images, but {dataset} has {len(names)}")

    random.Random(seed).shuffle(names)
    selected = names[offset : offset + samples]
    LOGGER.info("Fidelity images (%d, seed %d, offset %d): %s", samples, seed, offset, selected)
    images = read_images(dataset, selected)

    return [preprocess_image(images[name]) for name in selected]


def split_names(dataset: Path) -> list[str]:
    """The dataset's cal2017 images, sorted."""
    names = image_names(dataset, IMAGE_SUFFIXES)
    return [name for name in names if PurePosixPath(name).parent.name == CALIBRATION_SPLIT]


def preprocess_image(content: bytes) -> np.ndarray:
    """Return the model input for one encoded image: letterboxed RGB scaled to [0, 1], HWC float32."""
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
