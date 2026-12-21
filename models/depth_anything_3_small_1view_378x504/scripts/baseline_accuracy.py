r"""Score DA3-Small 378x504's converted FP32 graph on the 654 NYU Depth V2 test images, as accuracy.py scores the MPK.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/depth_anything_3_small_1view_378x504/scripts/requirements-accuracy.txt

    python models/depth_anything_3_small_1view_378x504/scripts/baseline_accuracy.py \
        --model-dir converted --dataset nyu-depth-v2-default=/path/to/nyu-depth-v2-default --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's frame listing across the archive's val, cal and test directories, its millimeter-PNG ground truth,
and its scorer: valid Eigen-crop pixels inside the retained field of view, a per-image least-squares scale and shift in
inverse depth, and AbsRel and delta1 averaged over the images. Pillow's antialiased bilinear resize stands in for
Neat's, but rounds the resized image to whole pixel values, which Neat does not. Then the image moves from HWC to the
graph's NCHW layout. The baseline runs model.onnx, the graph the builds compile, in FP32. It reads the registered JPEG
archive. Scores on NYU's original lossless PNG and float32 depth can differ.
"""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/baseline_accuracy.py

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from model_inputs import subset
from model_report import onnx_baseline, preproc
from PIL import Image
from preprocess import HEIGHT, MEAN, STD, WIDTH, cover_geometry
from surgery import INPUTS, OUTPUTS
from utils.accuracy_helpers import prefetched

# The archive spreads NYU's official test split across its val, cal and test directories.
SPLIT = "test"


def preprocess_image(image_rgb: np.ndarray) -> np.ndarray:
    """Resize an HWC uint8 RGB image to cover the model input, crop its center and normalize it, as HWC float32."""
    height, width = image_rgb.shape[:2]
    _, resized, (left, top) = cover_geometry(width, height)
    scaled = Image.fromarray(image_rgb).resize(resized, Image.Resampling.BILINEAR)
    cropped = np.asarray(scaled.crop((left, top, left + WIDTH, top + HEIGHT)))

    return preproc.normalize(cropped, MEAN, STD)


def predict(session: ort.InferenceSession, images: list[Path]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield each image's relative depth with its ground truth in selection order."""

    def load_sample(image: Path) -> tuple[np.ndarray, np.ndarray]:
        rgb, truth = accuracy.read_sample(image)
        pixels = preprocess_image(rgb).transpose(2, 0, 1)[None]
        return np.ascontiguousarray(pixels, dtype=np.float32), truth

    (name,) = INPUTS
    with contextlib.closing(prefetched(load_sample, images)) as samples:
        for pixels, truth in samples:
            yield accuracy.depth_output(session.run(list(OUTPUTS), {name: pixels})), truth


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    available = accuracy.frames(args.dataset_dir)
    images = subset.sample(available, args.limit)
    selected = images[:1] if args.validate_only else images

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    with contextlib.closing(predict(session, selected)) as predictions:
        metrics = accuracy.mean_scores(predictions, len(selected))

    if args.validate_only:
        return 0

    conditions = (
        f"{WIDTH}x{HEIGHT} antialiased bilinear cover resize and center crop, registered JPEG and "
        "millimeter-PNG archive, Eigen crop, per-image scale and shift in inverse depth"
    )
    names = [image.name for image in images]
    onnx_baseline.save(args, {graph: session}, names, len(available), metrics, conditions, split=SPLIT)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
