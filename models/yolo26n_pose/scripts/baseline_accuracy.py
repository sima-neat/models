r"""Score YOLO26n-pose's nine converted FP32 heads on the keypoint-labelled COCO val2017 images.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md
sets up. --model-dir is the directory that step 4 of docs/getting-started.md writes. $dataset is a directory with
val2017/ and annotations/person_keypoints_val2017.json.

    python models/yolo26n_pose/scripts/baseline_accuracy.py \
        --model-dir build/yolo26n_pose/onnx \
        --dataset "coco-2017-val=$dataset" \
        --output build/yolo26n_pose/baseline

It writes reference.json and reference-metrics.yaml to build/yolo26n_pose/baseline.

Use accuracy.py's image selection, RGB reader, COCO results and scorer. ONNX Runtime runs the graph instead of the MPK.
OpenCV and NumPy stand in for Neat's letterbox and YoloV26Pose decoder with inference.py's settings, no NMS and
whole-pixel boxes and keypoints. Resampling and float rounding can differ from the DevKit.
"""

from __future__ import annotations

import functools

import accuracy
import calibration
import numpy as np
import surgery
from inference import PosePredictions, Yolo26nPose
from model_report import boxdecode, onnx_baseline, preproc, yolo_instance_baseline

SELECTION = boxdecode.Selection(Yolo26nPose.TOP_K, Yolo26nPose.SCORE_THRESHOLD)
CONDITIONS = (
    f"{surgery.IMAGE_SIZE}x{surgery.IMAGE_SIZE} letterbox, top {Yolo26nPose.TOP_K}, "
    f"threshold {Yolo26nPose.SCORE_THRESHOLD}, no NMS, whole-pixel boxes and keypoints"
)


def prepare_image(image: np.ndarray) -> np.ndarray:
    """Letterbox an RGB image and scale it to [0, 1], HWC float32, as Neat's preprocessing does."""
    return preproc.letterbox(image, surgery.IMAGE_SIZE).astype(np.float32) / np.float32(255)


def decode_people(heads: list[np.ndarray], width: int, height: int) -> PosePredictions:
    """Decode the nine heads into people in pixels of the width x height image, as Neat's YoloV26Pose decoder does."""
    levels = len(surgery.STRIDES)
    boxes, logits, keypoints = (heads[start : start + levels] for start in range(0, 3 * levels, levels))
    rows, points = boxdecode.decode_pose(boxes, logits, keypoints, surgery.STRIDES, SELECTION)

    rows = boxdecode.restore(rows, surgery.IMAGE_SIZE, width, height)
    points = boxdecode.restore_keypoints(points, surgery.IMAGE_SIZE, width, height)

    # inference.py passes clamp_to, because rounding can move a far corner one pixel past the image.
    corners = rows[:, :4].clip(0, [width, height, width, height])

    return PosePredictions(boxes=corners, scores=rows[:, 4], keypoints=points)


def coco_people(heads: list[np.ndarray], record: dict, category: int) -> list[dict]:
    """Return one image's people as the COCO results accuracy.py scores."""
    people = decode_people(heads, record["width"], record["height"])

    return accuracy.coco_results(people, record["id"], category)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available, category = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    image_results = functools.partial(coco_people, category=category)
    detections = yolo_instance_baseline.predict(
        session, args.dataset_dir, records, accuracy, calibration, surgery, prepare_image, image_results
    )

    if args.validate_only:
        return 0

    if not detections:
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    onnx_baseline.save(args, {graph: session}, image_ids, available, metrics, CONDITIONS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
