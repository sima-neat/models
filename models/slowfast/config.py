"""Paths, model constants, and the shared logger."""

import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


EXAMPLE_ROOT = Path(__file__).resolve().parent
CHECKPOINT_URL = (
    "https://dl.fbaipublicfiles.com/pyslowfast/model_zoo/kinetics400/SLOWFAST_4x16_R50.pkl"
)
DEFAULT_SNAPSHOT = EXAMPLE_ROOT / "models" / "SLOWFAST_4x16_R50.pkl"
DEFAULT_ONNX = EXAMPLE_ROOT / "models" / "slowfast_4x16_r50.onnx"
DEFAULT_CALIB_DIR = EXAMPLE_ROOT / "data" / "kinetics400_val"
# CVDF host: https://github.com/cvdfoundation/kinetics-dataset
# Content-Length of the 20 validation parts summed on 2026-11-23: 30.355 GB.
K400_VAL_PARTS = 20
K400_VAL_CLIPS = 19906
K400_VAL_COMPRESSED_GB = 30.4
K400_VAL_PART_URL = "https://s3.amazonaws.com/kinetics/400/val/part_{index}.tar.gz"
K400_VAL_ANNOTATION_URL = "https://s3.amazonaws.com/kinetics/400/annotations/val.csv"

MODEL_NAME = "slowfast"
LOGITS_NAME = "logits"
NUM_CLASSES = 400
CROP = 224
SHORT_SIDE = 256
FAST_FRAMES = 32
SAMPLING_RATE = 2
ALPHA = 8
# pack_pathway_output: linspace(0, 31, 4).long() == (0, 10, 20, 31).
SLOW_INDEX = (0, 10, 20, 31)
FUSION_KERNEL = 5
FUSION_OUT_T = 4
FAST_CLIP_SHAPE = (1, 3, FAST_FRAMES, CROP, CROP)
# Graph inputs: one (N, C, H, W) image per fast frame. The slow pathway reads frames SLOW_INDEX.
FRAME_NAMES = tuple(f"frame_{t:02d}" for t in range(FAST_FRAMES))
FRAME_SHAPE = (1, 3, CROP, CROP)
MEAN = np.array([0.45, 0.45, 0.45], dtype=np.float32)
STD = np.array([0.225, 0.225, 0.225], dtype=np.float32)
SLOW_POOL_CHANNELS = 2048
FAST_POOL_CHANNELS = 256
POOL_CHANNELS = SLOW_POOL_CHANNELS + FAST_POOL_CHANNELS
# Fast frames carried on the channels of one tensor after the stem. The fast
# pathway is 8 to 64 channels wide; one frame per Conv2d leaves the MLA idle.
FAST_PACK = 4
PRECISION_CHOICES = ("w8a16", "int8", "bf16")
CALIBRATION_CHOICES = ("mse", "min_max", "moving_average", "entropy", "percentile")
LAYOUT_CHOICES = ("nhwc", "nchw")
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")

log = logging.getLogger("compile")
_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(logging.Formatter("[%(asctime)s %(levelname)s] %(message)s", "%H:%M:%S"))
log.addHandler(_handler)
log.setLevel(logging.INFO)
# Own handler, no propagation: the Model SDK raises the root logger to WARNING.
log.propagate = False


def restore_logging() -> None:
    """Re-enable ``log``. The Model SDK's logging config disables every logger that already exists."""
    log.disabled = False


def duration(seconds: float) -> str:
    minutes, secs = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s" if hours else f"{minutes}m{secs:02d}s"


@contextmanager
def stage(name: str):
    """Log the start of a pipeline stage, and its end with the elapsed time."""
    restore_logging()
    log.info("%s ...", name)
    start = time.monotonic()
    yield
    restore_logging()
    log.info("%s done in %s", name, duration(time.monotonic() - start))
