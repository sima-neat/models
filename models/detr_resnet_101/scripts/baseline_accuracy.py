r"""Score DETR ResNet-101's converted FP32 graph on COCO val2017.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md
sets up, with this model's requirements-accuracy.txt. --model-dir is the directory that step 4 of
docs/getting-started.md writes. $dataset is a directory with val2017/ and annotations/instances_val2017.json.

    python models/detr_resnet_101/scripts/baseline_accuracy.py \
        --model-dir build/detr_resnet_101/onnx \
        --dataset "coco-2017-val=$dataset" \
        --output build/detr_resnet_101/baseline

It writes reference.json and reference-metrics.yaml to build/detr_resnet_101/baseline.

The image selection, RGB reader and COCO scorer are accuracy.py's, and the default limits and unused category IDs are
DetrResnet101's. OpenCV stretches the RGB image and NumPy applies ImageNet normalization. The host applies softmax over
all classes, selects one foreground label per query and scales the sigmoid boxes to the image. As in the YOLO26
baseline, it rounds the box origin and size separately. Resampling and rounding can differ from native BoxDecode.
"""

from __future__ import annotations

from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
import surgery
from calibration import MEAN, STD
from inference import DetrResnet101
from model_report import detr_baseline, onnx_baseline
from surgery import INPUT_HEIGHT, INPUT_WIDTH

# DetrResnet101's default top_k and score_threshold, which accuracy.py measures with.
SETTINGS = detr_baseline.model_settings(DetrResnet101)
CONDITIONS = (
    f"{INPUT_WIDTH}x{INPUT_HEIGHT} stretch, ImageNet normalization, host DETR decode: softmax with no-object class, "
    f"top {SETTINGS['top_k']} queries, threshold {SETTINGS['score_threshold']}, whole-pixel boxes"
)


def predict(session: ort.InferenceSession, dataset_dir: Path, records: list[dict]) -> np.ndarray | list:
    """Run the graph on each image and return COCO rows decoded as Neat's DETR box decoder does."""
    rows = []

    def prepare(image: np.ndarray) -> np.ndarray:
        return detr_baseline.stretch(image, INPUT_WIDTH, INPUT_HEIGHT, MEAN, STD)

    def detect(record: dict, image: np.ndarray) -> None:
        logits, box_logits = onnx_baseline.run_heads(session, surgery, image)
        boxes = detr_baseline.detr_decode(logits, box_logits, (record["width"], record["height"]), **SETTINGS)
        # As DetrResnet101.detections() does, drop the unused COCO category slots.
        used = ~np.isin(boxes[:, 5], DetrResnet101.UNUSED_CATEGORIES)
        rows.append(accuracy.coco_rows(boxes[used], record["id"]))

    detr_baseline.predict(accuracy, dataset_dir, records, prepare, detect)

    return np.concatenate(rows) if rows else []


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    detections = predict(session, args.dataset_dir, records)
    if args.validate_only:
        return 0

    if not len(detections):
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    onnx_baseline.save(args, {graph: session}, image_ids, available, metrics, CONDITIONS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
