r"""Score YOLO-World M's converted FP32 text encoder and detector on COCO val2017.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md
sets up, with this model's requirements-accuracy.txt. --model-dir is the directory that step 4 of
docs/getting-started.md writes. $dataset is a directory with val2017/ and annotations/instances_val2017.json.

    python models/yolo_world_m/scripts/baseline_accuracy.py \
        --model-dir build/yolo_world_m/onnx \
        --dataset "coco-2017-val=$dataset" \
        --output build/yolo_world_m/baseline

It writes reference.json and reference-metrics.yaml to build/yolo_world_m/baseline.

The image selection, prompt names, category order and COCO scorer are accuracy.py's. The tokenizer, RGB reader and
letterbox are calibration.py's, which YoloWorldM.prepare_image repeats on the CPU. The FP32 text encoder encodes the
80 COCO names once, as YoloWorldM.encode_prompts() does with the BF16 MPK. boxdecode.py stands in for Neat's YoloV8
BoxDecode with inference.py's defaults: the best class probability of each cell, class-wise NMS and whole letterbox
pixels, which YoloWorldM.detections maps back to the image. FP64 decoding can round differently than the DevKit.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import IMAGE_SIZE, letterbox_geometry, preprocess_image, tokenize
from model_report import boxdecode, onnx_baseline
from model_report import yolo_detection_baseline as baseline
from surgery import DETECTOR_GRAPH, SLOTS, TEXT_ENCODER_GRAPH, TOKEN_TABLE_FILE, TOKENIZER_FILE

# YoloWorldM's default detection settings, which accuracy.py measures with. A host has no PyNeat, so it cannot import
# the class.
SELECTION = boxdecode.Selection(top_k=300, score_threshold=0.001, iou_threshold=0.7)
STRIDES = (8, 16, 32)
CONDITIONS = (
    f"FP32 CLIP text encoder, all {accuracy.COCO_CLASS_COUNT} COCO prompts, {IMAGE_SIZE}x{IMAGE_SIZE} letterbox, "
    f"best class per cell, {SELECTION}"
)


def encode_prompts(text_encoder: ort.InferenceSession, names: list[str], model_dir: Path) -> dict[str, np.ndarray]:
    """Return the detector's text_embeddings and prompt_mask for the names, one per slot."""
    table = np.load(model_dir / TOKEN_TABLE_FILE, mmap_mode="r", allow_pickle=False)
    lookup, selectors = tokenize(names, model_dir / TOKENIZER_FILE, table)

    return baseline.encode_prompts(text_encoder, lookup, selectors, SLOTS)


def detect(
    detector: ort.InferenceSession, prompts: dict[str, np.ndarray], image: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Return [x1, y1, x2, y2, score, class] rows in the pixels of the original width x height image."""
    # bbox_dfl_s8/16/32 then class_prob_s8/16/32, sigmoid probabilities.
    heads = detector.run(None, {"images": image, **prompts})
    boxes = boxdecode.decode_dfl(heads[:3], heads[3:], STRIDES, SELECTION, logits=False)
    # inference.py gives BoxDecode the letterbox itself as the image, then removes the padding on the CPU.
    boxes = boxdecode.restore(boxes, IMAGE_SIZE, IMAGE_SIZE, IMAGE_SIZE)

    return baseline.undo_letterbox(boxes, letterbox_geometry(width, height), width, height)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available, prompt_names, categories = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    text_graph = args.model_dir / TEXT_ENCODER_GRAPH
    detector_graph = args.model_dir / DETECTOR_GRAPH
    text_encoder = onnx_baseline.open_session(text_graph)
    detector = onnx_baseline.open_session(detector_graph)

    prompts = encode_prompts(text_encoder, prompt_names, args.model_dir)
    detections = baseline.predict(
        args.dataset_dir, records, categories, accuracy, preprocess_image, partial(detect, detector, prompts)
    )

    if args.validate_only:
        return 0

    if not len(detections):
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    graphs = {text_graph: text_encoder, detector_graph: detector}
    onnx_baseline.save(args, graphs, image_ids, available, metrics, CONDITIONS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
