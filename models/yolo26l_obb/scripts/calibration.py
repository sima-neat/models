"""Provide compile.py with letterboxed DOTA calibration tiles and accuracy scripts with decode_image."""

from __future__ import annotations

import math
import tarfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

IMAGE_SIZE = 1024
FILL = 114
# Ultralytics' DOTA split cuts 1024-pixel windows that overlap by 200 pixels.
TILE_STEP = IMAGE_SIZE - 200
# The dota-v1-0 cal variant lists its images in cal.txt, beside cal/images and cal/labelTxt.
CALIBRATION_LIST = "cal.txt"


def prepare_calibration_data(dataset: Path, sample_count: int) -> np.ndarray:
    """Return one busiest tile per cal.txt image as an NHWC float32 batch (the ONNX input is NCHW)."""
    names = calibration_names(dataset, sample_count)
    stems = {PurePosixPath(name).stem for name in names}
    files = _dataset_files(
        dataset,
        lambda name: name.startswith(("cal/images/", "cal/labelTxt/")) and PurePosixPath(name).stem in stems,
    )

    tiles = []
    for name in names:
        image = decode_image(files[f"cal/images/{name}"])
        height, width = image.shape[:2]
        labels = files[f"cal/labelTxt/{PurePosixPath(name).stem}.txt"]
        x0, y0, x1, y1 = busiest_window(width, height, label_centres(labels))
        tiles.append(preprocess_tile(image[y0:y1, x0:x1]))

    return np.stack(tiles)


def calibration_names(dataset: Path, count: int) -> list[str]:
    listing = _dataset_files(dataset, lambda name: name == CALIBRATION_LIST)
    if CALIBRATION_LIST not in listing:
        raise ValueError(f"the calibration dataset has no {CALIBRATION_LIST}")

    names = listing[CALIBRATION_LIST].decode().split()
    if count < 1 or len(names) < count:
        raise ValueError(f"cannot select {count} calibration images from {len(names)} listed images")

    return names[:count]


def _dataset_files(dataset: Path, wanted: Callable[[str], bool]) -> dict[str, bytes]:
    if dataset.is_dir():
        paths = (path for path in sorted(dataset.rglob("*")) if path.is_file())
        return {name: path.read_bytes() for path in paths if wanted(name := path.relative_to(dataset).as_posix())}

    if tarfile.is_tarfile(dataset):
        files = {}
        with tarfile.open(dataset) as archive:
            # Reading members in archive order streams the compressed tarball once.
            for member in archive:
                name = PurePosixPath(*PurePosixPath(member.name).parts[1:]).as_posix()
                if member.isfile() and wanted(name):
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise ValueError(f"could not read {member.name} from the dataset")
                    files[name] = stream.read()
        return files

    raise ValueError(f"unsupported calibration dataset input: {dataset}")


def decode_image(content: bytes) -> np.ndarray:
    """Decode an encoded image to RGB, ignoring EXIF orientation as the DOTA annotations do."""
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("could not decode image")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def label_centres(content: bytes) -> np.ndarray:
    rows = [line.split()[:8] for line in content.decode().splitlines() if len(line.split()) >= 9]
    return np.asarray(rows, dtype=np.float64).reshape(-1, 4, 2).mean(axis=1)


def busiest_window(width: int, height: int, centres: np.ndarray) -> tuple[int, int, int, int]:
    windows = tile_windows(width, height)
    x, y = centres.T
    counts = [np.count_nonzero((x >= x0) & (x < x1) & (y >= y0) & (y < y1)) for x0, y0, x1, y1 in windows]
    return windows[int(np.argmax(counts))]


def tile_windows(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Return the (x0, y0, x1, y1) windows of Ultralytics' DOTA split for one image, in its order."""

    def starts(size: int) -> list[int]:
        if size <= IMAGE_SIZE:
            return [0]
        values = [TILE_STEP * index for index in range(math.ceil((size - IMAGE_SIZE) / TILE_STEP + 1))]
        # Move the final window back to end at the edge so every window covers the same share of the image.
        values[-1] = min(values[-1], size - IMAGE_SIZE)
        return values

    return [(x, y, x + IMAGE_SIZE, y + IMAGE_SIZE) for x in starts(width) for y in starts(height)]


def preprocess_tile(tile: np.ndarray) -> np.ndarray:
    """Return the model input for one RGB tile: letterboxed and scaled to [0, 1], HWC float32."""
    return letterbox(tile).astype(np.float32) / np.float32(255)


def letterbox(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    resized, (left, top, right, bottom) = letterbox_geometry(width, height)
    if resized != (width, height):
        image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)

    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(FILL, FILL, FILL))


def letterbox_geometry(width: int, height: int) -> tuple[tuple[int, int], tuple[int, int, int, int]]:
    """Return Ultralytics' LetterBox resized (width, height) and (left, top, right, bottom) padding."""
    gain = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    resized = (round(width * gain), round(height * gain))
    pad_x, pad_y = (IMAGE_SIZE - resized[0]) / 2, (IMAGE_SIZE - resized[1]) / 2

    # The 0.1 offsets put an odd padding pixel on the right or bottom, as Ultralytics does.
    return resized, (round(pad_x - 0.1), round(pad_y - 0.1), round(pad_x + 0.1), round(pad_y + 0.1))
