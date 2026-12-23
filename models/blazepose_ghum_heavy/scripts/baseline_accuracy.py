"""Score BlazePose GHUM Heavy 3D's converted FP32 graph on COCO val2017 keypoints. See
docs/local-accuracy-development.md.

Shares accuracy.py's image selection, person crops, decoding, COCO results and scorer. ONNX Runtime runs the graph
instead of the MPK, and the CPU scales each 256x256 crop's pixels to [0, 1] in place of Neat. Run it with the OpenCV
that requirements-accuracy.txt pins: OpenCV 5.x rounds the crop's bilinear warpAffine differently.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import INPUT_SIZE, ROI_SCALE
from inference import BlazeposeGhumHeavy
from model_report import log, onnx_baseline
from model_report.accuracy import prefetched
from surgery import INPUT, OUTPUTS
from utils.accuracy_helpers import coco_row, person_category

CONDITIONS = (
    f"images that annotate exactly one person, cropped from its ground-truth box as a square {ROI_SCALE} times its "
    f"longer side, edge pixels repeated, resized to {INPUT_SIZE}x{INPUT_SIZE} in [0, 1]; landmarks refined with the "
    "heatmap; scored by pose presence"
)


def predict(
    session: ort.InferenceSession, dataset: Path, ground_truth: accuracy.COCO, image_ids: list[int]
) -> list[dict]:
    """Each image's COCO result, as accuracy.predict returns them for the MPK."""
    coco = ground_truth.dataset
    persons = accuracy.single_people(coco["annotations"])
    files = {record["id"]: record["file_name"] for record in coco["images"]}
    category_id = person_category(coco["categories"])

    def load_crop(image_id: int) -> accuracy.Crop:
        return accuracy.read_crop(dataset / accuracy.IMAGES / files[image_id], persons[image_id])

    detections = []
    with closing(prefetched(load_crop, image_ids)) as crops:
        for image_id, (left, top, side, pixels) in zip(image_ids, crops, strict=True):
            # The ONNX takes the crop channels-last, as the MPK does, with a batch axis.
            image = pixels.astype(np.float32)[None] / np.float32(255)
            pose = BlazeposeGhumHeavy.pose(session.run(OUTPUTS, {INPUT: image}), INPUT_SIZE, INPUT_SIZE)
            keypoints = accuracy.image_keypoints(pose, left, top, side)
            detections.append(coco_row(image_id, category_id, keypoints, pose.score))
    log(f"{len(image_ids)} images")
    return detections


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    selected = image_ids[:1] if args.validate_only else image_ids

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    detections = predict(session, args.dataset_dir, ground_truth, selected)

    if not args.validate_only:
        metrics = accuracy.evaluate(ground_truth, detections, image_ids)
        onnx_baseline.save(args, {graph: session}, image_ids, available, metrics, CONDITIONS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
