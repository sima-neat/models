"""PatchCore Wide ResNet-50-2 host preprocessing and the seeded imagenet-2012 cal images for compile.py and
baseline_accuracy.py."""

from __future__ import annotations

import random
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from model_inputs.images import image_names, read_images

# The patchcore-anomaly-detector example in sima-neat/apps: OpenCV's bilinear resize straight to 224x224, without a
# crop, so a defect at the edge of the frame stays in view, then ImageNet's mean and std, here in HWC order. Neat's
# bilinear stretch in inference.py applies the same steps on the DevKit.
SIZE = 224
RESCALE = np.float32(1 / 255)
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
# imagenet-2012/cal holds cal2012/<image>.
IMAGE_SUFFIXES = (".jpeg",)
CALIBRATION_SPLIT = "cal2012"
# The seed of the cal order calibration draws from, the one numerical_fidelity declares, so the two never share an
# image: calibration takes the first images of the order and fidelity a later span.
CALIBRATION_SEED = 42
MODEL_DIR = Path(__file__).resolve().parents[1]


def prepare_calibration_data(dataset: Path, samples: int) -> np.ndarray:
    """The first samples images of the seeded cal order, preprocessed and stacked in NHWC float32 order."""
    return load_images(dataset, calibration_names(dataset, CALIBRATION_SEED, 0, samples))


def fidelity_samples(dataset: Path) -> np.ndarray:
    """The preprocessed cal images model.yaml declares for the numerical fidelity comparison."""
    from model_registry.model import load_model

    selection = load_model(MODEL_DIR)["numerical_fidelity"]["selection"]
    names = calibration_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    return load_images(dataset, names)


def preprocess_image(content: bytes) -> np.ndarray:
    """Decode, resize and normalize one image into a float32 RGB HWC tensor."""
    bgr = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("cannot decode the image")
    rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    return (rgb.astype(np.float32) * RESCALE - MEAN) / STD


def calibration_names(dataset: Path, seed: int, offset: int, samples: int) -> list[str]:
    """samples cal images from offset in the order random.Random(seed) shuffles their sorted names into."""
    names = image_names(dataset, IMAGE_SUFFIXES)
    names = [name for name in names if PurePosixPath(name).parent.name == CALIBRATION_SPLIT]
    if offset + samples > len(names):
        raise ValueError(
            f"the selection needs {offset + samples} images, but {dataset} has {len(names)} under {CALIBRATION_SPLIT}/"
        )
    random.Random(seed).shuffle(names)
    return names[offset : offset + samples]


def load_images(dataset: Path, names: list[str]) -> np.ndarray:
    images = read_images(dataset, names)
    return np.stack([preprocess_image(images[name]) for name in names])
