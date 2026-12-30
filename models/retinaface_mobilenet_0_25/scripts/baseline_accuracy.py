"""Score RetinaFace MobileNet 0.25's nine converted FP32 heads on WIDER FACE val. See
docs/local-accuracy-development.md.

Shares accuracy.py's image selection and scorer, calibration.py's reader, and the inference class's source-size
shrink and CPU decoder with its settings. ONNX Runtime runs the heads in FP32, and preproc.py's letterbox and a mean
subtraction replace Neat's, whose sampler can round single pixels differently.
"""

from __future__ import annotations

import contextlib
import time
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
import surgery
from calibration import BGR_MEAN, FILL, IMAGE_SIZE, decode_image
from inference import RetinafaceMobilenet_0_25
from model_report import log, onnx_baseline, preproc
from model_report.accuracy import log_progress, prefetched

CONDITIONS = (
    f"{IMAGE_SIZE}x{IMAGE_SIZE} centered BGR letterbox on gray {FILL}, score above "
    f"{RetinafaceMobilenet_0_25.SCORE_THRESHOLD}, NMS IoU {RetinafaceMobilenet_0_25.NMS_IOU_THRESHOLD} over the top "
    f"{RetinafaceMobilenet_0_25.TOP_K}, at most {RetinafaceMobilenet_0_25.MAX_FACES} faces"
)


def predict(session: ort.InferenceSession, image_dir: Path, names: list[str]) -> dict[str, np.ndarray]:
    """Return the faces accuracy.py scores for each named image. An image may have none."""

    def load_image(name: str) -> tuple[np.ndarray, int, int]:
        image = decode_image((image_dir / name).read_bytes())
        height, width = image.shape[:2]
        return preprocess(image), width, height

    predictions = {}
    started = time.monotonic()
    with contextlib.closing(prefetched(load_image, names)) as images:
        for name, (image, width, height) in zip(names, images, strict=True):
            heads = onnx_baseline.run_heads(session, surgery, image)
            rows = RetinafaceMobilenet_0_25.decode(heads)
            predictions[name] = RetinafaceMobilenet_0_25.restore(rows, width, height)
            log_progress(len(predictions), len(names), started)

    return predictions


def preprocess(image: np.ndarray) -> np.ndarray:
    """Return a BGR image as the model input the class's Neat settings produce, NCHW float32."""
    image = RetinafaceMobilenet_0_25.fit_source(image)
    pixels = preproc.letterbox(image, IMAGE_SIZE, fill=FILL).astype(np.float32) - np.array(BGR_MEAN, np.float32)

    return pixels.transpose(2, 0, 1)[None]


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    root, ground_truth, names, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    selected = names[:1] if args.validate_only else names

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    predictions = predict(session, root / accuracy.IMAGES, selected)

    if args.validate_only:
        log(f"validated {selected[0]}: {len(predictions[selected[0]])} faces")
        return 0

    if not any(len(faces) for faces in predictions.values()):
        raise SystemExit(f"{args.model_id} produced no detections on the selected WIDER FACE images")

    metrics, _ = accuracy.evaluate(ground_truth, predictions, names)
    onnx_baseline.save(args, {graph: session}, names, available, metrics, CONDITIONS, split=accuracy.SPLIT)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
