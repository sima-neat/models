r"""Score YOLOv8s-obb's nine converted FP32 heads on DOTA-v1.0 val.

Run it on a host from the repository root. --model-dir is the directory that step 4 of docs/getting-started.md writes.
$dataset is a directory with val/images/ and val/labelTxt/.

    python -m pip install -e '.[dev]' -r models/yolov8s_obb/scripts/requirements-accuracy.txt

    python models/yolov8s_obb/scripts/baseline_accuracy.py \
        --model-dir build/yolov8s_obb/onnx \
        --dataset "dota-v1-0-val=$dataset" \
        --output build/yolov8s_obb/baseline

It writes reference.json and reference-metrics.yaml to build/yolov8s_obb/baseline. For CUDA, use onnxruntime-gpu in
place of the CPU onnxruntime package.

The image draw, the windows, their merge and the DOTA Task 1 scorer are accuracy.py's. ONNX Runtime runs each window in
FP32, and generic host code stands in for Neat's letterbox and YoloV8Obb box decoder with inference.py's settings.
OpenCV can round resized pixels differently from Neat, and the host decoder drops a box whose overlap equals the NMS
threshold, which Neat keeps.
"""

from __future__ import annotations

import contextlib
import time
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
import surgery
from calibration import IMAGE_SIZE, TILE_STEP, decode_image, tile_windows
from inference import OrientedDetections, Yolov8sObb
from model_report import obb_baseline, onnx_baseline, preproc
from utils.accuracy_helpers import MERGE_IOU, class_nms, log_progress, prefetched, window_image

SELECTION = obb_baseline.Selection(Yolov8sObb.TOP_K, Yolov8sObb.SCORE_THRESHOLD, Yolov8sObb.NMS_IOU)
CONDITIONS = (
    f"{IMAGE_SIZE}x{IMAGE_SIZE} windows every {TILE_STEP} pixels, letterbox, "
    f"best class per cell above {SELECTION.score_threshold}, "
    f"probabilistic-IoU Fast-NMS at {SELECTION.iou_threshold}, top {SELECTION.top_k} per window, "
    f"windows merged at IoU {MERGE_IOU}"
)


def decode(heads: list[np.ndarray]) -> np.ndarray:
    """Return one window's [x, y, w, h, angle, score, class] rows in model input pixels, as Neat's decoder does."""
    # bbox_0..2, class_logit_0..2, then angle_0..2, from stride 8 to 32.
    return obb_baseline.decode_dfl_obb(heads, surgery.STRIDES, SELECTION, class_nms)


def detect(session: ort.InferenceSession, tile: np.ndarray) -> np.ndarray:
    """Return one window's [x, y, w, h, angle, score, class] rows in tile pixels, as the model's infer() does."""
    height, width = tile.shape[:2]
    pixels = preproc.letterbox(tile, IMAGE_SIZE).astype(np.float32) / np.float32(255)
    batch = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])

    rows = decode(onnx_baseline.run_heads(session, surgery, batch))

    gain, _, (left, top, _, _) = preproc.letterbox_geometry(width, height, IMAGE_SIZE)
    rows[:, :2] = (rows[:, :2] - [left, top]) / gain
    rows[:, 2:4] /= gain

    return rows


def predict(session: ort.InferenceSession, image_dir: Path, names: list[str]) -> dict[str, OrientedDetections]:
    """Return each image's merged detections in sample order, from the windows accuracy.py runs."""

    def load_image(name: str) -> np.ndarray:
        return decode_image((image_dir / name).read_bytes())

    detections: dict[str, OrientedDetections] = {}
    tiles = 0

    started = time.monotonic()
    with contextlib.closing(prefetched(load_image, names)) as images:
        for name, image in zip(names, images, strict=True):
            height, width = image.shape[:2]
            window_rows = []

            for window in tile_windows(width, height):
                tile, origin = window_image(image, window)
                rows = detect(session, tile)
                rows[:, :2] += origin
                window_rows.append(rows)

            detections[name] = accuracy.merge_windows(window_rows)
            tiles += len(window_rows)
            log_progress(len(detections), len(names), tiles, started)

    return detections


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)
    names, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    selected = names[:1] if args.validate_only else names

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)
    detections = predict(session, args.dataset_dir / accuracy.IMAGES, selected)

    if args.validate_only:
        return 0

    if not any(len(predicted.scores) for predicted in detections.values()):
        raise SystemExit(f"{args.model_id} produced no detections on the selected DOTA images")

    metrics, _, _ = accuracy.evaluate(detections, args.dataset_dir / accuracy.LABELS)
    onnx_baseline.save(args, {graph: session}, names, available, metrics, CONDITIONS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
