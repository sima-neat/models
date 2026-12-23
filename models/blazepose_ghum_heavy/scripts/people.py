"""Provide calibration.py with the labelled people of a COCO keypoint split and their images.

accuracy.py loads this module on a DevKit through calibration.py, so it needs only the standard library.
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path, PurePosixPath

from model_inputs.images import image_names, read_images

IMAGE_SUFFIXES = (".jpg",)


def labelled_people(dataset: Path, split: str) -> list[dict]:
    """The split's non-crowd people with labelled keypoints, each with its image's file_name, in annotation order."""
    coco = _keypoint_annotations(dataset, f"person_keypoints_{split}.json")
    files = {image["id"]: image["file_name"] for image in coco["images"]}
    return [
        {**person, "file_name": files[person["image_id"]]}
        for person in coco["annotations"]
        if person["num_keypoints"] and not person["iscrowd"]
    ]


def person_images(dataset: Path, split: str, people: list[dict]) -> list[bytes]:
    """Each person's encoded image from the split, in the order of people."""
    paths = {
        PurePosixPath(name).name: name
        for name in image_names(dataset, IMAGE_SUFFIXES)
        if PurePosixPath(name).parent.name == split
    }
    missing = sorted({person["file_name"] for person in people} - set(paths))
    if missing:
        raise ValueError(f"{dataset} lacks {split} images {missing}")
    names = [paths[person["file_name"]] for person in people]
    images = read_images(dataset, names)
    return [images[name] for name in names]


def _keypoint_annotations(dataset: Path, filename: str) -> dict:
    content = None
    if dataset.is_dir():
        paths = sorted(dataset.rglob(filename))
        content = paths[0].read_bytes() if paths else None
    elif tarfile.is_tarfile(dataset):
        with tarfile.open(dataset) as archive:
            for member in archive:
                if member.isfile() and PurePosixPath(member.name).name == filename:
                    content = archive.extractfile(member).read()
                    break
    else:
        raise ValueError(f"{dataset} is neither a dataset directory nor a tar archive")
    if content is None:
        raise ValueError(f"{dataset} has no {filename}")
    return json.loads(content)
