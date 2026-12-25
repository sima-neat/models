"""Read Scene Flow views as LightStereo-L's side-by-side input, and score disparities as OpenStereo's Scene Flow
evaluation does."""

from __future__ import annotations

import io

import numpy as np

# Scene Flow views are 960x540, the size the model takes. The graph pads them to 544x960 itself.
HEIGHT, WIDTH = 540, 960
# cfgs/lightstereo/lightstereo_l_sceneflow.yaml normalizes RGB scaled to [0, 1] with the ImageNet mean and std.
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
# The model takes one side-by-side frame: the left view in the first WIDTH columns, the right view after it.
INPUT = "stereo"
# The config's EVALUATOR MAX_DISP: OpenStereo scores the pixels whose true disparity is above 0 and under 192.
MAX_DISPARITY = 192

Pair = tuple[str, str, str]


def preprocess_image(content: bytes) -> np.ndarray:
    """Return one view as model input: RGB scaled to [0, 1] and ImageNet-normalized, HWC float32."""
    from PIL import Image

    with Image.open(io.BytesIO(content)) as source:
        image = np.asarray(source.convert("RGB"), dtype=np.float32)
    if image.shape[:2] != (HEIGHT, WIDTH):
        raise ValueError(f"expected a {WIDTH}x{HEIGHT} view, found {image.shape[1]}x{image.shape[0]}")
    return (image / np.float32(255) - MEAN) / STD


def read_pfm(content: bytes) -> np.ndarray:
    """Return a one-channel PFM, such as a Scene Flow disparity map, as float32 rows from the top."""
    stream = io.BytesIO(content)
    if stream.readline().strip() != b"Pf":
        raise ValueError("expected a one-channel PFM")
    width, height = (int(value) for value in stream.readline().split())
    scale = float(stream.readline())
    data = np.frombuffer(stream.read(4 * width * height), "<f4" if scale < 0 else ">f4")
    return np.flipud(data.reshape(height, width)).astype(np.float32)


def end_point_error(disparity: np.ndarray, truth: np.ndarray) -> float:
    """OpenStereo's per-image EPE: the mean absolute error over pixels whose true disparity is above 0 and under 192,
    and 0 for an image with no such pixel."""
    valid = (truth > 0) & (truth < MAX_DISPARITY)
    if not valid.any():
        return 0.0
    return float(np.mean(np.abs(disparity.reshape(truth.shape) - truth)[valid]))
