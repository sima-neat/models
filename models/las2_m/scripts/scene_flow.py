"""Read Scene Flow views as LAS2-M's stacked input, and score its disparities."""

from __future__ import annotations

import io

import numpy as np

# The size of each view the model takes. Both are multiples of 32, the backbone's total stride.
HEIGHT, WIDTH = 352, 640
# A build can take the same views stretched in width only. Its disparities grow by the same factor.
WIDTHS = (WIDTH, 960, 1280)
# Scene Flow views are 960x540. Two thirds of that is 640x360, whose first and last 4 rows are cropped.
SOURCE_HEIGHT, SOURCE_WIDTH = 540, 960
SCALE = WIDTH / SOURCE_WIDTH
SCALED_HEIGHT = 360
CROP = (SCALED_HEIGHT - HEIGHT) // 2
# Upstream normalizes RGB scaled to [0, 1] with the ImageNet mean and standard deviation.
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
# The model takes one stacked frame: the left view in the first HEIGHT rows, the right view after it.
INPUT = "stereo"
# The cost volume covers disparities under 192, and only pixels in that range are scored.
MAX_DISPARITY = 192

Pair = tuple[str, str, str]


def preprocess_image(content: bytes, width: int = WIDTH) -> np.ndarray:
    """Return one view as model input: 640x352 RGB, stretched to the build's width, scaled to [0, 1] and
    ImageNet-normalized, HWC float32."""
    from PIL import Image

    with Image.open(io.BytesIO(content)) as source:
        if source.size != (SOURCE_WIDTH, SOURCE_HEIGHT):
            raise ValueError(f"expected a {SOURCE_WIDTH}x{SOURCE_HEIGHT} view, found {source.width}x{source.height}")
        scaled = source.convert("RGB").resize((WIDTH, SCALED_HEIGHT), Image.Resampling.BILINEAR)
        if width != WIDTH:
            scaled = scaled.resize((width, SCALED_HEIGHT), Image.Resampling.BILINEAR)
    image = np.asarray(scaled, dtype=np.float32)[CROP : CROP + HEIGHT]
    return (image / np.float32(255) - MEAN) / STD


# Copied from models/lightstereo_s/scripts/scene_flow.py
def read_pfm(content: bytes) -> np.ndarray:
    """Return a one-channel PFM, such as a Scene Flow disparity map, as float32 rows from the top."""
    stream = io.BytesIO(content)
    if stream.readline().strip() != b"Pf":
        raise ValueError("expected a one-channel PFM")
    width, height = (int(value) for value in stream.readline().split())
    scale = float(stream.readline())
    data = np.frombuffer(stream.read(4 * width * height), "<f4" if scale < 0 else ">f4")
    return np.flipud(data.reshape(height, width)).astype(np.float32)


def model_disparity(truth: np.ndarray, width: int = WIDTH) -> np.ndarray:
    """Return a 960x540 disparity map on the grid of a build that takes views of this width, in its pixels.

    Each pixel takes the nearest value, because averaging across a depth edge would invent a disparity between the
    two surfaces.
    """
    rows = ((np.arange(HEIGHT) + CROP + 0.5) / SCALE).astype(int)
    column_scale = width / SOURCE_WIDTH
    columns = ((np.arange(width) + 0.5) / column_scale).astype(int)
    return truth[np.ix_(rows, columns)] * np.float32(column_scale)


def end_point_error(disparity: np.ndarray, truth: np.ndarray) -> float:
    """The mean absolute error over pixels whose true disparity is above 0 and under 192, and 0 for an image with no
    such pixel."""
    valid = (truth > 0) & (truth < MAX_DISPARITY)
    if not valid.any():
        return 0.0
    return float(np.mean(np.abs(disparity.reshape(truth.shape) - truth)[valid]))
