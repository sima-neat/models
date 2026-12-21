"""Crop a person from a labelled box for BlazePose, and select the calibration and fidelity people.

The crop is a square centered on the person's box, its side 1.65 times the box's longer side, not rotated. Outside
the image it repeats the image's edge pixels, and it is resized bilinearly to 256x256 in [0, 1]. The example
application in model.yaml's example_app crops 1.65 times its person boxes too.
"""

from __future__ import annotations

import json
import random
import tarfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import numpy as np
from model_inputs.images import image_names, read_images

MODEL_DIR = Path(__file__).resolve().parents[1]
INPUT_SIZE = 256
IMAGE_SUFFIXES = (".jpg",)
ROI_SCALE = 1.65
# Calibration draws only from cal2017, so no scored val2017 person calibrates the model.
CALIBRATION_SPLIT = "cal2017"
KEYPOINT_ANNOTATIONS = f"person_keypoints_{CALIBRATION_SPLIT}.json"
CALIBRATION_SEED = 20260930


def crop_square(box: Sequence[float]) -> tuple[float, float, float]:
    """The left, top and side of the square cropped around a person's x, y, width, height box."""
    x, y, width, height = box
    side = ROI_SCALE * max(width, height)
    if side <= 0:
        raise ValueError(f"empty person box {list(box)}")
    return x + (width - side) / 2, y + (height - side) / 2, side


def crop_pixels(image: np.ndarray, left: float, top: float, side: float) -> np.ndarray:
    """One square of an RGB image as 256x256 HWC uint8, its corners on the square's."""
    import cv2

    scale = INPUT_SIZE / side
    matrix = np.array([[scale, 0, -left * scale], [0, scale, -top * scale]])
    return cv2.warpAffine(
        image, matrix, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def crop(image: np.ndarray, left: float, top: float, side: float) -> np.ndarray:
    """The model input for one square of an RGB image: 256x256 HWC float32 in [0, 1], its corners on the square's."""
    return crop_pixels(image, left, top, side).astype(np.float32) / np.float32(255)


def decode_image(content: bytes) -> np.ndarray:
    """Decode an encoded image to RGB, ignoring EXIF orientation as the COCO annotations do."""
    import cv2

    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("could not decode image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _keypoint_annotations(dataset: Path) -> dict:
    """The cal2017 keypoint annotations of an extracted directory or a tar archive."""
    content = None
    if dataset.is_dir():
        paths = sorted(dataset.rglob(KEYPOINT_ANNOTATIONS))
        content = paths[0].read_bytes() if paths else None
    elif tarfile.is_tarfile(dataset):
        with tarfile.open(dataset) as archive:
            for member in archive:
                if member.isfile() and PurePosixPath(member.name).name == KEYPOINT_ANNOTATIONS:
                    content = archive.extractfile(member).read()
                    break
    else:
        raise ValueError(f"{dataset} is neither a dataset directory nor a tar archive")
    if content is None:
        raise ValueError(f"{dataset} has no {KEYPOINT_ANNOTATIONS}")
    return json.loads(content)


def labelled_people(dataset: Path) -> list[dict]:
    """The cal2017 people accuracy.py would score, non-crowd with labelled keypoints, in annotation order."""
    coco = _keypoint_annotations(dataset)
    files = {image["id"]: image["file_name"] for image in coco["images"]}
    return [
        {**person, "file_name": files[person["image_id"]]}
        for person in coco["annotations"]
        if person["num_keypoints"] and not person["iscrowd"]
    ]


def calibration_people(dataset: Path, count: int) -> list[dict]:
    """A seeded sample of the labelled cal2017 people."""
    people = labelled_people(dataset)
    if count < 1 or len(people) < count:
        raise ValueError(
            f"cannot select {count} calibration people from {len(people)} labelled {CALIBRATION_SPLIT} people"
        )
    return random.Random(CALIBRATION_SEED).sample(people, count)


def fidelity_people(dataset: Path, seed: int, offset: int, count: int) -> list[dict]:
    """count labelled cal2017 people from offset in a seeded order, as model.yaml's numerical_fidelity selects."""
    people = labelled_people(dataset)
    if offset + count > len(people):
        raise ValueError(
            f"the selection needs {offset + count} people, and {dataset} labels {len(people)} in {CALIBRATION_SPLIT}"
        )
    random.Random(seed).shuffle(people)
    return people[offset : offset + count]


def person_crops(dataset: Path, people: list[dict]) -> np.ndarray:
    """Each person cropped from its cal2017 image as the model is fed, as one NHWC float32 batch."""
    paths = {
        PurePosixPath(name).name: name
        for name in image_names(dataset, IMAGE_SUFFIXES)
        if PurePosixPath(name).parent.name == CALIBRATION_SPLIT
    }
    missing = sorted({person["file_name"] for person in people} - set(paths))
    if missing:
        raise ValueError(f"{dataset} lacks {CALIBRATION_SPLIT} images {missing}")
    images = read_images(dataset, {paths[person["file_name"]] for person in people})
    return np.stack(
        [crop(decode_image(images[paths[person["file_name"]]]), *crop_square(person["bbox"])) for person in people]
    )


def prepare_calibration_data(dataset: Path, count: int) -> np.ndarray:
    """The selected calibration people, each cropped as the model is fed, as one NHWC float32 batch."""
    return person_crops(dataset, calibration_people(dataset, count))


def fidelity_samples(dataset: Path) -> np.ndarray:
    """The person crops model.yaml selects for the fidelity comparison, as one NHWC float32 batch."""
    # Deferred so DevKit callers (accuracy.py) can import this module without model_registry.
    from model_registry.model import load_model

    selection = load_model(MODEL_DIR)["numerical_fidelity"]["selection"]
    people = fidelity_people(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    return person_crops(dataset, people)
