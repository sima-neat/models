r"""Score YOLO11n-obb's converted FP32 heads on DOTA-v1.0 val.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolo11n_obb/scripts/requirements-accuracy.txt

    python models/yolo11n_obb/scripts/baseline_accuracy.py \
        --model-dir converted --dataset dota-v1-0-val=/path/to/dota --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection and DOTA Task 1 scorer, calibration.py's image reader and window
letterbox, and Yolo11nObb's windows, head decoding, NMS and window merge, as infer() runs them.
ONNX Runtime runs each window in place of the MPK, so the only difference from the DevKit path is
the network's precision.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import decode_image, preprocess_tile
from inference import IMAGE_SIZE, TILE_STEP, OrientedDetections, Yolo11nObb
from model_report import log, onnx_baseline
from surgery import INPUT, OUTPUTS


def detect(session: ort.InferenceSession, image: np.ndarray) -> OrientedDetections:
    """Run every window of one RGB image and merge their detections, as Yolo11nObb.infer() does."""
    height, width = image.shape[:2]
    window_detections = []

    for window in Yolo11nObb.tile_windows(width, height):
        x0, y0, x1, y1 = window
        tile = preprocess_tile(image[y0:y1, x0:x1])
        batch = np.ascontiguousarray(tile.transpose(2, 0, 1)[None])

        # decode_window reads the heads in the MPK's NHWC layout.
        heads = [head.transpose(0, 2, 3, 1) for head in session.run(OUTPUTS, {INPUT: batch})]
        window_detections.append(Yolo11nObb.decode_window(heads, window, width, height))

    merged = Yolo11nObb.merge(np.concatenate(window_detections))
    boxes = merged[:, :5]

    return OrientedDetections(
        boxes=boxes,
        corners=Yolo11nObb.corners(boxes),
        scores=merged[:, 5],
        class_ids=merged[:, 6].astype(np.int64),
    )


def predict(session: ort.InferenceSession, image_dir: Path, names: list[str]) -> dict[str, OrientedDetections]:
    def load_image(name: str) -> np.ndarray:
        return decode_image((image_dir / name).read_bytes())

    detections = {}
    total = len(names)
    with contextlib.closing(accuracy.prefetched(load_image, names)) as images:
        for count, (name, image) in enumerate(zip(names, images, strict=True), start=1):
            detections[name] = detect(session, image)

            if count == 1 or count % 50 == 0 or count == total:
                log(f"{count}/{total} images")

    return detections


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    names, available = accuracy.select_images(args.dataset_dir, args.limit)
    selected = names[:1] if args.validate_only else names

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    detections = predict(session, args.dataset_dir / accuracy.IMAGES, selected)

    if args.validate_only:
        return 0

    if not any(len(found.scores) for found in detections.values()):
        raise SystemExit("YOLO11n-obb produced no detections on the selected DOTA images")

    metrics, _ = accuracy.score(detections, args.dataset_dir / accuracy.LABELS)
    measured = {name: metrics[name] for name in accuracy.METRICS}

    conditions = (
        f"{IMAGE_SIZE}x{IMAGE_SIZE} windows every {TILE_STEP} pixels, letterbox, "
        f"multi-label scores above {Yolo11nObb.SCORE_THRESHOLD}, probabilistic-IoU Fast-NMS at {Yolo11nObb.NMS_IOU}, "
        f"top {Yolo11nObb.MAX_DET} per window, windows merged at IoU {Yolo11nObb.MERGE_IOU}"
    )
    onnx_baseline.save(args, {graph: session}, names, available, measured, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
