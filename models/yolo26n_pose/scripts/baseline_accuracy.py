r"""Score YOLO26n-pose's nine converted FP32 heads on the keypoint-labelled COCO val2017 images.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolo26n_pose/scripts/requirements-accuracy.txt

    python models/yolo26n_pose/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader, COCO results and scorer, calibration.py's letterbox, which
inference.py repeats, and inference.py's decoder.
ONNX Runtime runs the graph instead of the MPK, and its NCHW heads are transposed to the MPK's NHWC layout.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import decode_image, letterbox
from faster_coco_eval import COCO
from inference import IMAGE_SIZE, Yolo26nPose
from model_inputs import subset
from model_report import log, onnx_baseline
from surgery import INPUT, OUTPUTS


def preprocess(image: np.ndarray) -> np.ndarray:
    """Letterbox RGB pixels as Yolo26nPose.input_tensor does and return one NCHW image."""
    scaled = letterbox(image).astype(np.float32) / np.float32(255)

    return np.ascontiguousarray(scaled.transpose(2, 0, 1)[None])


def predict(session: ort.InferenceSession, image_dir: Path, records: list[dict], category: int) -> list[dict]:
    def load_image(record: dict) -> np.ndarray:
        image = decode_image((image_dir / record["file_name"]).read_bytes())
        annotated = (record["height"], record["width"])
        if image.shape[:2] != annotated:
            raise ValueError(f"{record['file_name']} decodes to {image.shape[:2]}, annotated as {annotated}")

        return preprocess(image)

    detections = []
    total = len(records)
    with contextlib.closing(accuracy.prefetched(load_image, records)) as images:
        for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
            heads = session.run(OUTPUTS, {INPUT: image})
            outputs = [head.transpose(0, 2, 3, 1) for head in heads]
            people = Yolo26nPose.decode(outputs, record["width"], record["height"])
            detections.extend(accuracy.coco_results(people, record["id"], category))

            if count == 1 or count % 250 == 0 or count == total:
                log(f"{count}/{total} images")

    return detections


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(args.dataset_dir / accuracy.ANNOTATIONS))
    available = accuracy.scored_image_ids(ground_truth)
    image_ids = subset.sample(available, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)
    categories = ground_truth.getCatIds()
    if len(categories) != 1:
        raise SystemExit(f"expected the single COCO person category, found {categories}")

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    detections = predict(session, args.dataset_dir / accuracy.IMAGES, records, categories[0])

    if args.validate_only:
        return 0

    if not detections:
        raise SystemExit("YOLO26n-pose produced no detections on the selected COCO images")

    with contextlib.redirect_stdout(io.StringIO()):
        results = ground_truth.loadRes(detections)
    stats = accuracy.score(ground_truth, results, "keypoints", image_ids)
    stats |= accuracy.score(ground_truth, results, "bbox", image_ids)
    metrics = {name: stats[name] for name in accuracy.METRICS}

    conditions = (
        f"{IMAGE_SIZE}x{IMAGE_SIZE} letterbox, top {Yolo26nPose.TOP_K}, "
        f"threshold {Yolo26nPose.SCORE_THRESHOLD}, no NMS"
    )
    onnx_baseline.save(args, {graph: session}, image_ids, len(available), metrics, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
