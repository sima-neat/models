"""Mask2Former's image preprocessing, which accuracy.py applies before the backbone.

Every component builds with BF16 weights and activations and skips calibration, so this module selects no
calibration samples.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

IMAGE_SIZE = 384  # same as surgery.IMAGE_SIZE
# The checkpoint's ImageNet normalization, on 0-255 RGB.
MEAN = np.asarray([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.asarray([58.395, 57.12, 57.375], dtype=np.float32)


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """An RGB uint8 HWC image as the backbone's float32 HWC input: stretched bilinearly to IMAGE_SIZE x IMAGE_SIZE
    and normalized, as transformers' Mask2Former image processor does.

    At this input size, stretching scored higher COCO mask AP than resizing the longer side and padding (float32,
    200 seeded val2017 images: 0.397 against 0.374).
    """
    resized = Image.fromarray(image).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return (np.asarray(resized, np.float32) - MEAN) / STD
