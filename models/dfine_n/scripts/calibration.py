"""Select and preprocess D-FINE images, and select the decoder's top proposals.

compile.py imports the calibration and fidelity image selection, the preprocessing, prepare_calibration_data and
decoder_inputs, the host step between the backbone and the decoder. The benchmark tests compare inference.py's copy
of that step with this one on a host, so this module loads without the Model Compiler.
"""

from __future__ import annotations

import io
import random
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from model_inputs.images import image_names, read_images
from PIL import Image

IMAGE_SIZE = 640
QUERY_COUNT = 300
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".webp")
# A COCO root can hold val2017/ beside cal2017/. Calibration and fidelity then draw only from cal2017/ and its
# subfolders, so no scored val2017 image calibrates or measures the model; a dataset without cal2017/ supplies all
# of its images.
CALIBRATION_SPLIT = "cal2017"
# D-FINE takes RGB scaled to [0, 1] with no ImageNet mean or std.
MEAN = np.zeros(3, np.float32)
STD = np.ones(3, np.float32)


def prepare_calibration_data(dataset: Path, names: Sequence[str], input_name: str) -> Iterable[Any]:
    """The backbone's calibration images as the compiler's NHWC input stream."""
    from afe.apis.defines import InputName
    from afe.core.utils import convert_data_generator_to_iterable
    from sima_utils.data.data_generator import DataGenerator

    images = load_images(dataset, names)
    if images.dtype != np.float32 or not np.isfinite(images).all():
        raise ValueError("Expected finite float32 calibration tensors")
    return convert_data_generator_to_iterable(DataGenerator({InputName(input_name): to_afe_layout(images)}))


def load_images(dataset: Path, names: Sequence[str]) -> np.ndarray:
    if not names:
        raise ValueError("at least one image must be selected")
    images = read_images(dataset, names)
    return np.stack([preprocess_image(images[name]) for name in names])


def preprocess_image(content: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(content)) as image:
        resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (array - MEAN[:, None, None]) / STD[:, None, None]


def to_afe_layout(array: np.ndarray) -> np.ndarray:
    if array.ndim == 4:
        array = array.transpose(0, 2, 3, 1)
    return np.ascontiguousarray(array)


def calibration_names(
    parameters: dict[str, dict[str, Any]], dataset: Path | None, fidelity_dataset: Path, selection: dict[str, Any]
) -> tuple[str, ...]:
    """The backbone's calibration images, or none when it skips calibration.

    Calibration takes the first images of the fidelity selection's seeded shuffle of the same dataset, and fidelity
    starts at the selection's offset after them, so no fidelity image calibrates.
    """
    if "calibration_samples" not in parameters["backbone"]:
        return ()
    count = parameters["backbone"]["calibration_samples"]
    if dataset is None:
        raise ValueError("calibrated components require --dataset")
    if dataset != fidelity_dataset or selection["offset"] < count:
        raise ValueError("Use the same verified dataset with disjoint calibration/fidelity images")
    return select_images(dataset, selection["seed"], 0, count)


def select_images(dataset: Path, seed: int, start: int, count: int) -> tuple[str, ...]:
    """Return images start to start + count of the seeded shuffle of calibration_split_names."""
    names = calibration_split_names(dataset)
    if start < 0 or count < 1:
        raise ValueError("an image selection needs a non-negative start and a positive count")
    if len(names) < start + count:
        raise ValueError(f"dataset contains {len(names)} images, but {start + count} are required")
    random.Random(seed).shuffle(names)
    return tuple(names[start : start + count])


def calibration_split_names(dataset: Path) -> list[str]:
    """The images calibration and fidelity draw from: cal2017's if the dataset has any, else all of its images."""
    names = image_names(dataset, IMAGE_SUFFIXES)
    split = [name for name in names if CALIBRATION_SPLIT in PurePosixPath(name).parent.parts]
    return split or names


def decoder_inputs(outputs):
    memory, content, scores, references = outputs
    return memory, *select_top_queries(scores, content, references)


def select_top_queries(scores, content, reference_logits):
    """Gather content and raw references in stable Top300 order, never attention memory."""
    if scores.shape != (1, 2000) or content.shape != (1, 2000, 128) or reference_logits.shape != (1, 2000, 4):
        raise ValueError("Unexpected Nano proposal boundary")
    if any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (scores, content, reference_logits)):
        raise ValueError("Expected finite float32 proposal tensors")
    order = np.argsort(-scores, axis=1, kind="stable")[0, :QUERY_COUNT]
    return tuple(x[0, order, :].reshape(1, QUERY_COUNT, x.shape[-1]) for x in (content, reference_logits))
