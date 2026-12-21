"""EdgeTAM's accuracy support: DAVIS palette mask reading.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def read_object_ids(path: Path) -> np.ndarray:
    """A frame's palette annotation: 0 is background, value k is object k."""
    return np.asarray(Image.open(path))
