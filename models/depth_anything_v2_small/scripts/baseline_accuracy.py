r"""Score Depth Anything V2 Small's converted FP32 graph on NYU Depth V2's official 654-image test split.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/depth_anything_v2_small/scripts/requirements-accuracy.txt

    python models/depth_anything_v2_small/scripts/baseline_accuracy.py \
        --model-dir converted --dataset nyu-depth-v2-val=/path/to/nyu-depth-v2-val --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, ground-truth reader and MiDaS scorer: align_corners interpolation to 640x480,
per-image scale and shift in inverse depth, a 10 m cap, and AbsRel and delta1 averaged over the images.
calibration.preprocess_image scales, resizes bicubically and normalizes as DepthAnythingV2Small.image_tensor does
on the DevKit's CPU, then the image moves from HWC to the graph's NCHW layout. The baseline runs model.onnx, the
folded graph the w16a16 and w8a16 builds compile, in FP32; the DevKit quantizes it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import HEIGHT, VALIDATION_SPLIT, WIDTH, preprocess_image
from model_inputs import subset
from model_report import onnx_baseline
from surgery import INPUT, OUTPUT, OUTPUT_SHAPE


def predict(session: ort.InferenceSession, root: Path, images: list[Path]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield each image's inverse depth with its ground truth in selection order."""

    def load_sample(image: Path) -> tuple[np.ndarray, np.ndarray]:
        _, depth = accuracy.read_sample(root, image)
        channels = preprocess_image(image.read_bytes()).transpose(2, 0, 1)
        return np.ascontiguousarray(channels[None], dtype=np.float32), depth

    with contextlib.closing(accuracy.prefetched(load_sample, images)) as samples:
        for image, (pixels, depth) in zip(images, samples, strict=True):
            (prediction,) = session.run([OUTPUT], {INPUT: pixels})
            if list(prediction.shape) != OUTPUT_SHAPE or not np.isfinite(prediction).all():
                raise ValueError(f"{image.name}: expected a finite {OUTPUT_SHAPE} depth map, got {prediction.shape}")

            yield prediction[0], depth


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    available = sorted((args.dataset_dir / VALIDATION_SPLIT).glob("rgb_*.jpg"))
    if len(available) != accuracy.FRAMES:
        raise SystemExit(f"expected all {accuracy.FRAMES} NYU test images, found {len(available)}")

    images = subset.sample(available, args.limit)
    selected = images[:1] if args.validate_only else images

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    with contextlib.closing(predict(session, args.dataset_dir, selected)) as predictions:
        abs_rel, delta1 = accuracy.mean_scores(selected, predictions)

    if args.validate_only:
        return 0

    metrics = {"abs_rel": abs_rel, "delta1": delta1}
    conditions = f"{WIDTH}x{HEIGHT} bicubic stretch, per-image scale and shift in inverse depth, 10 m cap"
    names = [image.name for image in images]
    onnx_baseline.save(args, {graph: session}, names, len(available), metrics, conditions, split=VALIDATION_SPLIT)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
