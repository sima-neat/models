r"""Score YOLO26n-seg's ten converted FP32 heads and mask prototypes on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolo26n_seg/scripts/requirements-accuracy.txt

    python models/yolo26n_seg/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader, COCO results with RLE masks and scorer, and inference.py's letterbox
and decoder. ONNX Runtime runs the graph instead of the MPK, and its NCHW outputs are transposed to the MPK's NHWC
layout. Masks decode in this process rather than in accuracy.py's decoder pool.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import decode_image
from inference import IMAGE_SIZE, Yolo26nSeg
from model_report import log, onnx_baseline
from surgery import INPUT, OUTPUTS


def predict(
    session: ort.InferenceSession,
    image_dir: Path,
    records: list[dict],
    categories: np.ndarray,
) -> list[dict]:
    def load_image(record: dict) -> np.ndarray:
        image = decode_image((image_dir / record["file_name"]).read_bytes())
        annotated = (record["height"], record["width"])
        if image.shape[:2] != annotated:
            raise ValueError(f"{record['file_name']} decodes to {image.shape[:2]}, annotated as {annotated}")

        letterboxed = Yolo26nSeg.prepare_image(image)
        return np.ascontiguousarray(letterboxed.transpose(2, 0, 1)[None])

    detections = []
    total = len(records)
    with contextlib.closing(accuracy.prefetched(load_image, records)) as images:
        for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
            heads = session.run(OUTPUTS, {INPUT: image})
            outputs = [np.ascontiguousarray(head.transpose(0, 2, 3, 1)) for head in heads]
            detections.extend(accuracy.coco_results(outputs, record, categories))

            if count == 1 or count % 250 == 0 or count == total:
                log(f"{count}/{total} images")

    return detections


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available, categories = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    detections = predict(session, args.dataset_dir / accuracy.IMAGES, records, categories)

    if args.validate_only:
        return 0

    if not detections:
        raise SystemExit("YOLO26n-seg produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)

    conditions = (
        f"{IMAGE_SIZE}x{IMAGE_SIZE} letterbox, top {Yolo26nSeg.TOP_K} anchors then anchor/class pairs, "
        f"threshold {Yolo26nSeg.SCORE_THRESHOLD}, no NMS"
    )
    onnx_baseline.save(args, {graph: session}, image_ids, available, metrics, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
