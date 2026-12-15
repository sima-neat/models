"""SlowFast R50 4x16 clip sampling, preprocessing and Kinetics-400 video selection, for compile.py and accuracy.py.

A clip is one view of a Kinetics-400 video: 32 frames spread over the middle 64 frames at 30 fps, each resized to a
256-pixel short side, center-cropped to 224x224 and normalized. PySlowFast's decoder picks the same frames when it
takes one temporal view; its test setting averages 10 temporal views and 3 crops of 256x256. The fast pathway reads
all 32 frames and the slow pathway 4 of them, each with its frames stacked along the height.
"""

from __future__ import annotations

import json
import math
import random
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

FAST_FRAMES = 32
# DATA.SAMPLING_RATE and DATA.TARGET_FPS: the 32 frames span 64 frames of a 30 fps video.
SAMPLING_RATE = 2
TARGET_FPS = 30
# PySlowFast's PackPathway takes the slow frames at torch.linspace(0, 31, 4).long().
SLOW_FRAMES = [0, 10, 20, 31]
SHORT_SIDE = 256
CROP = 224
# DATA.MEAN and DATA.STD, the same for each RGB channel.
MEAN = np.float32(0.45)
STD = np.float32(0.225)
CLASSES = 400
# kinetics-400/cal holds cal/<clip>.mp4 and kinetics-400/mini holds val/<clip>.mp4, each with
# annotations/labels_<split>.json, whose category IDs are the Kinetics-400 class indices in alphabetical order.
VIDEO_SUFFIX = ".mp4"
CALIBRATION_SPLIT = "cal"
CALIBRATION_SEED = 42
VALIDATION_SPLIT = "val"


def frame_indices(frame_count: int, fps: float) -> np.ndarray:
    """The 32 frames of the video's middle window, spaced as PySlowFast's decoder spaces one temporal view's frames."""
    window = SAMPLING_RATE * FAST_FRAMES * fps / TARGET_FPS
    start = math.floor(max(frame_count - window, 0) / 2)
    indices = np.linspace(start, start + window - 1, FAST_FRAMES)
    return np.clip(indices, 0, frame_count - 1).astype(np.int64)


def preprocess_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """Resize a decoded frame to a 256-pixel short side, crop its 224x224 center and normalize it, as RGB HWC."""
    height, width = frame_bgr.shape[:2]
    if width < height:
        size = (SHORT_SIDE, math.floor(height / width * SHORT_SIDE))
    else:
        size = (math.floor(width / height * SHORT_SIDE), SHORT_SIDE)
    # PySlowFast resizes float frames bilinearly, without antialiasing, as INTER_LINEAR does.
    resized = cv2.resize(frame_bgr.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    top = math.ceil((resized.shape[0] - CROP) / 2)
    left = math.ceil((resized.shape[1] - CROP) / 2)
    rgb = resized[top : top + CROP, left : left + CROP, ::-1]
    return (rgb / 255 - MEAN) / STD


def read_clip(path: Path) -> np.ndarray:
    """The video's center view as 32 preprocessed frames, float32 in (T, H, W, C) order."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"OpenCV cannot open the video {path}")
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if frame_count < 1 or fps <= 0:
            raise ValueError(f"{path} reports {frame_count} frames at {fps} fps")
        indices = frame_indices(frame_count, fps)
        wanted = set(indices.tolist())
        frames: dict[int, np.ndarray] = {}
        for index in range(int(indices[-1]) + 1):
            # grab() decodes without converting a frame the clip skips.
            if not capture.grab():
                break
            if index in wanted:
                frames[index] = preprocess_frame(capture.retrieve()[1])
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"OpenCV decoded no frame of {path}")
    # A stream shorter than its reported length repeats its last decoded frame, as PySlowFast clamps an index.
    last = frames[max(frames)]
    return np.stack([frames.get(index, last) for index in indices.tolist()])


def stacked_pathways(clips: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The model's slow and fast inputs for one clip in (T, H, W, C) order, or for a batch of them.

    Each input stacks its frames along the height, (T*H, W, C), so frame t's row h becomes row t*H + h.
    """
    slow = clips[..., SLOW_FRAMES, :, :, :]
    return tuple(frames.reshape(*frames.shape[:-4], -1, *frames.shape[-2:]) for frames in (slow, clips))


def split_names(dataset: Path, split: str) -> list[str]:
    """The split's videos relative to the dataset root, from its extracted directory or its tar archive, sorted."""
    if dataset.is_dir():
        names = [path.relative_to(dataset).as_posix() for path in dataset.rglob(f"*{VIDEO_SUFFIX}")]
    elif tarfile.is_tarfile(dataset):
        with tarfile.open(dataset) as archive:
            names = [member.name.removeprefix("./") for member in archive.getmembers() if member.isfile()]
    else:
        raise ValueError(f"{dataset} is neither a dataset directory nor a tar archive")
    # macOS tar writes a "._<name>" companion beside a file; it holds no video.
    videos = sorted(
        name
        for name in names
        if name.endswith(VIDEO_SUFFIX)
        and PurePosixPath(name).parent.name == split
        and not PurePosixPath(name).name.startswith("._")
    )
    if not videos:
        raise ValueError(f"{dataset} has no {VIDEO_SUFFIX} videos under {split}/")
    return videos


def seeded_names(dataset: Path, seed: int, offset: int, count: int) -> list[str]:
    """count calibration videos from position offset of the split shuffled with seed."""
    names = split_names(dataset, CALIBRATION_SPLIT)
    if offset + count > len(names):
        raise ValueError(
            f"the selection needs {offset + count} {CALIBRATION_SPLIT} videos, but {dataset} has {len(names)}"
        )
    random.Random(seed).shuffle(names)
    return names[offset : offset + count]


def read_clips(dataset: Path, names: list[str]) -> list[np.ndarray]:
    """Each named video's center view, from the extracted directory or from the tar archive read through once."""
    if dataset.is_dir():
        return [read_clip(dataset / name) for name in names]
    with tempfile.TemporaryDirectory(prefix="kinetics-400-") as temporary:
        # OpenCV decodes only files, so each selected video is written out first.
        wanted = set(names)
        paths: dict[str, Path] = {}
        with tarfile.open(dataset, "r|*") as archive:
            for member in archive:
                name = member.name.removeprefix("./")
                if name in wanted and member.isfile():
                    paths[name] = Path(temporary) / f"{len(paths)}{VIDEO_SUFFIX}"
                    paths[name].write_bytes(archive.extractfile(member).read())
        missing = sorted(wanted - set(paths))
        if missing:
            raise ValueError(f"{dataset} is missing {len(missing)} requested videos, such as {missing[0]}")
        return [read_clip(paths[name]) for name in names]


def calibration_clips(dataset: Path, count: int) -> np.ndarray:
    """A seeded sample of the calibration videos' center views, stacked in (N, T, H, W, C) order."""
    return np.stack(read_clips(dataset, seeded_names(dataset, CALIBRATION_SEED, 0, count)))


def validation_labels(dataset: Path) -> dict[str, int]:
    """Each validation video's class index, from the extracted dataset's labels file."""
    labels = json.loads((dataset / "annotations" / f"labels_{VALIDATION_SPLIT}.json").read_text(encoding="utf-8"))
    if len(labels["categories"]) != CLASSES:
        raise ValueError(f"expected {CLASSES} validation classes, found {len(labels['categories'])}")
    names = {video["id"]: f"{VALIDATION_SPLIT}/{video['file_name']}" for video in labels["videos"]}
    return {names[annotation["video_id"]]: annotation["category_id"] for annotation in labels["annotations"]}
