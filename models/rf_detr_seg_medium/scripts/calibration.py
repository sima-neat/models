"""Select and preprocess RF-DETR images, and select the decoder's top proposals.

compile.py imports the calibration and fidelity image selection, the preprocessing, prepare_calibration_data and
select_top_proposals, the host step between the backbone and the decoder. fp32_baseline_accuracy.py imports the
preprocessing constants and select_top_proposals, and the benchmark tests compare inference.py's copy of that step
with this one on a host, so this module loads without the Model Compiler.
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

IMAGE_SIZE = 432
QUERY_COUNT = 200
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".webp")
# A COCO root can hold val2017/ beside cal2017/. Calibration and fidelity then draw only from cal2017/ and its
# subfolders, so no scored val2017 image calibrates or measures the model; a dataset without cal2017/ supplies all
# of its images.
CALIBRATION_SPLIT = "cal2017"
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def prepare_calibration_data(inputs: dict[str, np.ndarray]) -> Iterable[dict]:
    """Return one component's calibration batches, by input name, as Model Compiler calibration data.

    The backbone calibrates on load_images of the calibration images. The decoder calibrates on the features and
    top proposals the quantized backbone produces for the same images, which compile.py computes. Each rank-four
    batch becomes NHWC, the layout the compiler takes calibration data in, while the ONNX inputs are NCHW.
    """
    from afe.apis.defines import InputName
    from afe.core.utils import convert_data_generator_to_iterable
    from sima_utils.data.data_generator import DataGenerator

    batches = {InputName(name): to_afe_layout(batch) for name, batch in inputs.items()}

    return convert_data_generator_to_iterable(DataGenerator(batches))


def to_afe_layout(array: np.ndarray) -> np.ndarray:
    if array.ndim == 4:
        array = array.transpose(0, 2, 3, 1)
    return np.ascontiguousarray(array)


def calibration_names(
    component_parameters: dict[str, dict[str, Any]],
    dataset: Path | None,
    fidelity_dataset: Path,
    selection: dict[str, Any],
) -> tuple[str, ...]:
    """Select the calibration images of the components that calibrate.

    Calibration takes the first images of the fidelity selection's seeded shuffle of the same dataset, and fidelity
    starts at the selection's offset after them, so no fidelity image calibrates.
    """
    counts = {
        int(parameters["calibration_samples"])
        for parameters in component_parameters.values()
        if "calibration_samples" in parameters
    }

    if not counts:
        return ()

    if len(counts) > 1:
        raise ValueError("calibrated components must use the same images")

    (count,) = counts

    if dataset is None:
        raise ValueError("calibrated components require --dataset")

    if dataset != fidelity_dataset:
        raise ValueError("RF-DETR calibration and fidelity must use the same verified dataset")

    if int(selection["offset"]) < count:
        raise ValueError("fidelity selection must begin after the calibration images")

    return select_images(dataset, int(selection["seed"]), 0, count)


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


def fidelity_names(dataset: Path, selection: dict[str, Any]) -> tuple[str, ...]:
    """Select the images numerical_fidelity in model.yaml declares."""
    return select_images(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))


def load_images(dataset: Path, names: Sequence[str]) -> np.ndarray:
    if not names:
        raise ValueError("at least one image must be selected")
    images = read_images(dataset, names)
    return np.stack([preprocess_image(images[name]) for name in names])


def preprocess_image(content: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(content)) as image:
        resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (array - MEAN) / STD


def select_top_proposals(scores: np.ndarray, boxes: np.ndarray, count: int = QUERY_COUNT) -> np.ndarray:
    """Return the boxes of the highest-scoring proposals, keeping equal scores in their original order."""
    if scores.ndim != 2 or boxes.ndim != 3 or boxes.shape[2] != 4:
        raise ValueError(f"unexpected proposal shapes: scores={scores.shape}, boxes={boxes.shape}")
    if scores.shape != boxes.shape[:2]:
        raise ValueError(f"proposal count mismatch: scores={scores.shape}, boxes={boxes.shape}")
    if count < 1 or scores.shape[1] < count:
        raise ValueError(f"cannot select {count} proposals from {scores.shape[1]}")
    if not np.isfinite(scores).all() or not np.isfinite(boxes).all():
        raise ValueError("proposal scores and boxes must be finite")
    indices = np.argsort(-scores, axis=1, kind="stable")[:, :count]
    return np.take_along_axis(boxes, indices[..., None], axis=1).astype(np.float32)
