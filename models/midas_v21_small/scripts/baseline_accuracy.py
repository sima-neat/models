"""Score MiDaS v2.1 Small's converted FP32 ONNX graph on NYU Depth V2's 654-image test split.

See docs/local-accuracy-development.md for host setup. Shares accuracy.py's dataset selection, ground-truth reader,
and MiDaS scorer; replaces Neat with OpenCV bicubic resize, pixel clamping, and FP32 ONNX Runtime on model.onnx.
"""

# Copied from models/depth_anything_v2_small/scripts/baseline_accuracy.py

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

import accuracy
import cv2
import numpy as np
import onnxruntime as ort
from calibration import HEIGHT, MEAN, STD, WIDTH
from model_report import onnx_baseline, preproc
from model_report.accuracy import prefetched
from surgery import INPUT, OUTPUT, OUTPUT_SHAPE


def preprocess_image(image_rgb: np.ndarray) -> np.ndarray:
    """Stretch an HWC uint8 RGB image to the model input and normalize to HWC float32."""
    resized = cv2.resize(image_rgb.astype(np.float32), (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)

    return preproc.normalize(np.clip(resized, 0, 255), MEAN, STD)


def predict(session: ort.InferenceSession, root: Path, images: list[Path]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    def load_sample(image: Path) -> tuple[np.ndarray, np.ndarray]:
        rgb, depth = accuracy.read_sample(root, image)
        channels = preprocess_image(rgb).transpose(2, 0, 1)
        return np.ascontiguousarray(channels[None], dtype=np.float32), depth

    with contextlib.closing(prefetched(load_sample, images)) as samples:
        for image, (pixels, depth) in zip(images, samples, strict=True):
            (prediction,) = session.run([OUTPUT], {INPUT: pixels})
            if prediction.shape != OUTPUT_SHAPE or not np.isfinite(prediction).all():
                raise ValueError(f"{image.name}: expected a finite {OUTPUT_SHAPE} depth map, got {prediction.shape}")

            yield prediction[0], depth


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    images, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    selected = images[:1] if args.validate_only else images

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    with contextlib.closing(predict(session, args.dataset_dir, selected)) as predictions:
        abs_rel, delta1 = accuracy.mean_scores(selected, predictions)

    if args.validate_only:
        return 0

    metrics = {"abs_rel": abs_rel, "delta1": delta1}
    conditions = (
        f"{WIDTH}x{HEIGHT} bicubic stretch with pixels clamped to 0-255 as Neat does, prediction resized bicubically "
        "to 640x480, per-image scale and shift in inverse depth, 10 m cap"
    )
    names = [image.name for image in images]
    onnx_baseline.save(args, {graph: session}, names, available, metrics, conditions, split=accuracy.VALIDATION_SPLIT)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
